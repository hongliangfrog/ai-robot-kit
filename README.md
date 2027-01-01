<div align="center">

# ai-robot-kit (WDH1 Home Robot)

**A unified open-source home robot kit: software stack, Blender CAD, URDF, BOM & body deliverables**  
Consolidating `robot-system` · `robot-blender` · `robot-body` into one clean repository

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Model-Blender%20%2B%20URDF%20%2B%20GLB-EA7600?style=flat-square&logo=blender&logoColor=white" alt="Blender" />
  <img src="https://img.shields.io/badge/Stack-Python%20%2B%20Docker%20%2B%20Firmware-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Robot-WDH1%20Wheeled%20Humanoid-0f172a?style=flat-square" alt="WDH1" />
</p>

<p>
  <a href="README.zh-CN.md">中文说明</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="#modules">Modules</a>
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

## Repository Structure

```text
robot-system/     Full robot software stack (configs, contracts, demos, deploy, docker, docs, firmware, protos, tests)
robot-blender/    WDH1 wheeled humanoid Blender source, parametric build scripts, URDF, GLB, renders & BOM CSV
robot-body/       Robot body Blender assets and deliverables
```

## Modules

| Module | What's Inside |
| --- | --- |
| **`robot-system/`** | Core software packages, interface contracts, firmware, Docker configs, deployment scripts, demos, and tests |
| **`robot-blender/`** | `WDH1_wheeled_humanoid.blend`, `WDH1.glb`, `urdf/`, `build_robot.py`, orthographic renders, and `WDH1_accessories_BOM.csv` |
| **`robot-body/`** | Additional body `blender/` files and `deliverables/` |

## License

[MIT License](LICENSE)
