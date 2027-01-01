<div align="center">

# ai-robot-kit（WDH1 家庭机器人套件）

**一体化开源家庭机器人工程：软件栈 + Blender 建模 + URDF + GLB + BOM 清单**  
汇总原 `kiro_ai_robots`、`ai_robot_blender`、`ai_robots_body` 三个子工程

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Model-Blender%20%2B%20URDF%20%2B%20GLB-EA7600?style=flat-square&logo=blender&logoColor=white" alt="Blender" />
  <img src="https://img.shields.io/badge/Stack-Python%20%2B%20Docker%20%2B%20Firmware-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Robot-WDH1%20Wheeled%20Humanoid-0f172a?style=flat-square" alt="WDH1" />
</p>

<p>
  <a href="README.md">English</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="#模块说明">模块说明</a>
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

## 仓库结构

```text
robot-system/     机器人软件与系统工程（configs、contracts、demos、deploy、docker、docs、firmware、protos、tests）
robot-blender/    WDH1 轮式人形机器人 Blender 源文件、参数化构建脚本、URDF、GLB、渲染图与 BOM 清单
robot-body/       机器人本体 blender/ 与 deliverables/ 资产
```

## 模块说明

| 模块 | 说明 |
| --- | --- |
| **`robot-system/`** | 核心软件包、接口契约、固件、Docker 配置、部署脚本、Demo 与测试 |
| **`robot-blender/`** | `WDH1_wheeled_humanoid.blend`、`WDH1.glb`、`urdf/`、`build_robot.py`、正/侧/顶/剖视图与 `WDH1_accessories_BOM.csv` |
| **`robot-body/`** | 机器人本体 `blender/` 与 `deliverables/` |

## 开源协议

[MIT License](LICENSE)
