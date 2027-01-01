"""失败原因 → 错误码 / 人话 / 建议动作（产品升级方案 v4 §4.3）。"""

from __future__ import annotations

import unittest

from emb_apps.explain import catalog, explain

# 系统中实际会产生的原因字符串（来源见 emb_task.behavior_tree、emb_skills、emb_apps.robot_service）
KNOWN: dict[str, str] = {
    "completed": "OK-000",
    # 迭代 v8（样例不能带行尾空格：explain 会先 strip，测试比较原文）
    "assembly: 运行中挂载与装配清单不一致：cmd_filters: monitor → none": "E-SYS-006",
    "localization_lost": "E-LOC-003",  # 第三轮 v3
    "collision_monitor:stale": "E-DEV-002",
    "HardwareError: force_overload": "E-SAF-004",  # 迭代 v14
    "config: 导航配置已修改但未生效（需要重启服务）：home_real.yaml": "E-SYS-007",  # 迭代 v48
    "imu: 陀螺仪连续读取失败 12 次，航向已回退轮速": "E-DEV-007",  # 迭代 v15
    "HardwareError: no_force_sensor": "E-MAN-018",
    "planning_failed: 指令为空": "E-CMD-001",
    "planning_failed: 没有规则能解析：唱歌": "E-CMD-002",
    "estop: operator_estop": "E-SAF-001",
    "estop: shutdown": "E-SAF-003",
    "aborted: safety_estop:joint_limit:2,workspace": "E-SAF-002",
    "self_check_failed: 相机帧率 3 fps": "E-BOOT-001",
    "relocalize_failed：请把机器人推到已知地点（如充电桩）后 /relocalize 或 /reset": "E-LOC-001",
    "relocalize: relocalize_failed": "E-LOC-001",
    "boot_error: RuntimeError: x": "E-BOOT-002",
    "battery: 电量 8% 过低": "E-PWR-001",
    "charge: not_on_charger": "E-PWR-002",
    "recharge_failed: not_on_charger": "E-PWR-002",
    "recharge_exception: boom": "E-PWR-003",
    "interrupt_handler_failed: low_battery: 0.18": "E-PWR-003",
    "pick: not_found: cube": "E-MAN-001",
    "pick: grasp_missed": "E-MAN-002",
    "dropped_in_transit": "E-MAN-003",
    "place: not_holding": "E-MAN-004",
    "place: location_not_found: bowl": "E-MAN-005",
    "place: unknown_location: shelf": "E-MAN-005",
    "pick: unreachable: 目标 [0.5 0 0] 不在机械臂工作空间内": "E-MAN-006",
    "pick: dock_failed: timeout": "E-MAN-006",
    "pick: 没有空闲的手臂": "E-MAN-007",
    "navigate_to: blocked": "E-NAV-001",
    "navigate_to: no_path_after_block: 路径为空": "E-NAV-001",
    "navigate_to: no_path: 路径为空": "E-NAV-002",
    "navigate_to: timeout": "E-NAV-003",
    "go_home: timeout": "E-NAV-003",
    "ConfigError: 未知地点 'attic'，可选 ['home']": "E-NAV-004",
    "localization: 扫描匹配得分 0.30 < 0.4（可能跟丢，需要重定位）": "E-LOC-002",
    "camera:head: TimeoutError: 1 s 没有新帧": "E-DEV-001",
    "lidar: HardwareError: 超过 0.5 s 没有新扫描": "E-DEV-002",
    "base: HardwareError: 下位机急停": "E-DEV-003",
    "arm:left: 舵机温度 72°C > 65°C，停止实验休息（方案 6.4.6）": "E-DEV-005",
    "arm:right: 舵机电压 10.1 V < 11.0 V": "E-DEV-006",
    "arm:left: HardwareError: 串口断开": "E-DEV-004",
    "aborted: stale_action": "E-SYS-001",
    "pick: timeout": "E-SYS-001",
    "task_exception: KeyError: 'x'": "E-SYS-002",
    "skill_not_implemented: wipe": "E-SYS-003",
    "needs_clarification": "Q-000",
    "planning_failed: 找不到“遥控器”": "E-CMD-003",
    "planning_failed: 不知道“阳台”是哪里": "E-CMD-003",
    "look_at: unknown_surface: attic": "E-MAN-008",
    "pick_object: not_found: obj_3": "E-MAN-001",
    "localization: 定位丢失（置信度 0.10，需要重定位）": "E-LOC-003",
    "cancelled: operator_cancel": "Q-001",
    "pick_object: precondition_failed: 手里已经拿着 obj_1": "E-SYS-004",
    # 能力盘点 2026-09-29
    "pick_object: ungraspable: material_transparent": "E-MAN-010",
    "pick_object: ungraspable: too_wide_for_gripper": "E-MAN-011",
    "pick_bimanual: too_small_for_bimanual": "E-MAN-011",
    "pick_object: ungraspable: too_thin_for_gripper": "E-MAN-012",
    "pick_object: too_heavy: 0.60 kg": "E-MAN-013",
    "pick_bimanual: bimanual_slip": "E-MAN-014",
    "open_part: stalled: drawer_1": "E-MAN-015",
    "press_button: press_failed: timeout": "E-MAN-016",
    "open_part: not_found: drawer_9": "E-MAN-017",
    "navigate_to: terrain_blocked: step 0.04 m": "E-NAV-005",
    "navigate_to: floor_transition: elevator:2F": "E-NAV-006",
}


class ExplainTest(unittest.TestCase):
    def test_known_reasons_map_to_specific_codes(self) -> None:
        for reason, code in KNOWN.items():
            with self.subTest(reason=reason):
                ex = explain(reason)
                self.assertEqual(ex.code, code)
                self.assertEqual(ex.detail, reason)

    def test_every_failure_has_title_and_advice(self) -> None:
        for reason in KNOWN:
            if explain(reason).severity == "info":
                continue
            ex = explain(reason)
            with self.subTest(reason=reason):
                self.assertTrue(ex.title)
                self.assertTrue(ex.advice)
                self.assertIn(ex.severity, {"warning", "critical"})

    def test_unknown_reason_falls_back(self) -> None:
        ex = explain("something new")
        self.assertEqual(ex.code, "E-SYS-999")
        self.assertIn("call_help", ex.actions)
        self.assertEqual(explain("").code, "E-SYS-999")

    def test_critical_errors_offer_reset(self) -> None:
        for reason in KNOWN:
            ex = explain(reason)
            if ex.severity == "critical" and ex.code != "E-SAF-003":
                with self.subTest(reason=reason):
                    self.assertTrue({"reset", "relocalize"} & set(ex.actions))

    def test_catalog_unique_and_complete(self) -> None:
        cat = catalog()
        codes = [c["code"] for c in cat]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertTrue(set(KNOWN.values()) <= set(codes))
        self.assertIn("E-SYS-999", codes)


if __name__ == "__main__":
    unittest.main()
