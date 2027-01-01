"""失败原因 → 错误码 + 人话 + 建议动作（产品升级方案 v4 §4.3，"失败可解释率 100%"）。

内部原因字符串（`task.reason`、`fault_reason`、健康问题）面向开发者，例如 `pick: grasp_missed`、
`navigate_to: no_path: 路径为空`、`estop: operator_estop`。操作员看不懂，也不知道该做什么。

本模块把它们映射到稳定的错误码（`E-<领域>-<编号>`）：

- `title`：一句话告诉用户发生了什么；
- `advice`：用户下一步能做什么（按可操作性排序）；
- `actions`：控制台可以直接给出的按钮（`retry` 重试任务、`reset` 故障复位、`relocalize` 重新定位、
  `cancel` 取消、`call_help` 请工程师）；
- `severity`：`info`（已自动处理）/ `warning`（任务失败，机器人可继续用）/ `critical`（机器人停机，需要人处理）。

规则按顺序匹配，第一条命中即返回；兜底规则 `E-SYS-999` 保证任何原因都有解释，并保留原文 `detail` 供工程师排查。
新增失败原因时在这里加一条规则并补测试（`test_apps_explain.py` 会检查已知原因全部被具体规则覆盖）。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

# 控制台按钮
RETRY, RESET, RELOCALIZE, CANCEL, CALL_HELP = "retry", "reset", "relocalize", "cancel", "call_help"


@dataclass(frozen=True)
class Explanation:
    code: str
    severity: str
    title: str
    advice: str
    actions: tuple[str, ...]
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["actions"] = list(self.actions)
        return d


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    code: str
    severity: str
    title: str
    advice: str
    actions: tuple[str, ...]


def _r(pattern: str, code: str, severity: str, title: str, advice: str, *actions: str) -> _Rule:
    return _Rule(re.compile(pattern), code, severity, title, advice, tuple(actions))


# 顺序重要：更具体的在前。模式匹配的是去掉技能前缀之前的完整原因字符串。
_RULES: tuple[_Rule, ...] = (
    # ---- 成功 / 已自动处理
    _r(
        r"^completed$",
        "OK-000",
        "info",
        "任务完成",
        "",
    ),
    # ---- 指令理解
    _r(
        r"^planning_failed: 指令为空",
        "E-CMD-001",
        "warning",
        "没有收到指令内容",
        "请输入要做的事，例如“把红色方块放到碗里”。",
    ),
    _r(
        r"^needs_clarification$",
        "Q-000",
        "info",
        "需要你确认一下",
        "机器人不确定你指的是哪一个（或放到哪里），请在控制台选择。",
    ),
    _r(
        r"^planning_failed: (找不到|不知道|去不了)",
        "E-CMD-003",
        "warning",
        "不知道你说的是哪个 / 哪里",
        "换个说法描述它（颜色、大小、在哪张桌子上），或者先让机器人去那边看一眼。",
        RETRY,
    ),
    _r(
        r"unknown_surface",
        "E-MAN-008",
        "warning",
        "不认识这个台面",
        "这个台面还没有在地图上登记。请管理员在导航配置 world.surfaces 中添加。",
        CANCEL,
    ),
    _r(
        r"^planning_failed",
        "E-CMD-002",
        "warning",
        "没听懂这条指令",
        "换一种说法试试，说清楚“拿什么”和“放到哪里”，例如“把杯子放到柜台上”。"
        "可说的地点和物体见控制台的“地点”列表。",
    ),
    # ---- 安全
    _r(
        r"^estop: shutdown",
        "E-SAF-003",
        "critical",
        "服务正在关机",
        "机器人已安全停止。重新启动服务后即可继续使用。",
    ),
    _r(
        r"^estop:",
        "E-SAF-001",
        "critical",
        "急停已触发，机器人已停止",
        "确认周围没有人和障碍、机器人姿态正常后，点击“复位”。如果是硬件急停按钮，先旋开按钮。",
        RESET,
    ),
    _r(
        r"safety_estop",
        "E-SAF-002",
        "critical",
        "安全保护让手臂紧急停止",
        "手臂的动作超出了安全范围（位置、速度或力）。检查手臂附近是否有人或障碍物，"
        "清理后点击“复位”。反复出现请联系工程师。",
        RESET,
        CALL_HELP,
    ),
    _r(
        # 迭代 v14：力传感器过载锁存，力控技能已中止
        r"force_overload",
        "E-SAF-004",
        "critical",
        "手腕受力过大，已停止",
        "手臂压到了东西或被卡住，力超过安全上限。确认手臂周围没有被夹住的东西、手臂已经不受力后，点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"no_force_sensor",
        "E-MAN-018",
        "warning",
        "这个动作需要力传感器",
        "擦拭、插入这类需要感觉力气大小的动作，这台机器人没有装力传感器，做不了。",
        CANCEL,
    ),
    # ---- 开机 / 自检
    _r(
        r"^self_check_failed",
        "E-BOOT-001",
        "critical",
        "开机自检没有通过",
        "有设备没有正常工作（详情见下方）。检查线缆和电源后点击“复位”重新自检。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"^relocalize_failed|relocalize: relocalize_failed",
        "E-LOC-001",
        "critical",
        "机器人不知道自己在哪里",
        "把机器人推到充电桩或任一已命名地点附近，然后点击“重新定位”；或者在地图上点出它的位置。",
        RELOCALIZE,
        RESET,
    ),
    _r(
        r"^boot_error",
        "E-BOOT-002",
        "critical",
        "启动时出错",
        "点击“复位”重试。如果仍然失败，导出诊断包并联系工程师。",
        RESET,
        CALL_HELP,
    ),
    # ---- 电量 / 充电
    _r(
        r"^battery: |电量 .* 过低",
        "E-PWR-001",
        "critical",
        "电量过低",
        "请把机器人推到充电桩上充电，或接上充电器。充到 30% 以上后点击“复位”。",
        RESET,
    ),
    _r(
        r"not_on_charger",
        "E-PWR-002",
        "warning",
        "没有对准充电桩",
        "机器人到了充电桩但没接上电。检查充电桩是否通电、触点是否干净、周围是否有东西挡住。",
        RETRY,
        RESET,
    ),
    _r(
        r"^recharge_(failed|exception)|interrupt_handler_failed: low_battery",
        "E-PWR-003",
        "critical",
        "自动回充失败",
        "机器人电量不足，但没能回到充电桩。请手动把它推到充电桩上，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    # ---- 抓取 / 放置
    _r(
        r"pick(_object)?: not_found: (?P<obj>\S+)",
        "E-MAN-001",
        "warning",
        "没有找到要拿的东西",
        "机器人在那里没有看到这个物体。确认它在工作台上、没有被挡住，然后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"grasp_missed",
        "E-MAN-002",
        "warning",
        "没抓住",
        "机器人试了几次都没有抓住。把物体挪到桌面中间、不要贴着其他东西，然后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"dropped_in_transit",
        "E-MAN-003",
        "warning",
        "东西在路上掉了",
        "机器人发现手里的东西掉了，而且没能重新拿到。请把它放回原处后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"not_holding",
        "E-MAN-004",
        "warning",
        "手里没有东西可放",
        "机器人以为自己拿着东西，但手是空的。确认物体位置后重新下达完整指令。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"(place: )?(location_not_found|unknown_location): (?P<loc>\S+)",
        "E-MAN-005",
        "warning",
        "找不到要放的位置",
        "没有看到放置目标（例如碗不在柜台上）。把目标放到平常的位置后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"dock_failed|unreachable",
        "E-MAN-006",
        "warning",
        "手臂够不到",
        "物体离机器人太远或太靠里。把它往桌边挪一点（离边缘 10 ~ 20 cm），然后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    # （材质 / 尺寸 / 负载 / 部件的规则统一在下方"能力盘点 2026-09-29"一组；此处曾有一组编号冲突的旧规则，
    #  因为按顺序先匹配，它会遮蔽下方正确的编号，已删除）
    _r(
        r"policy_load_failed|no_policy",
        "E-SYS-005",
        "warning",
        "学习模型没有加载成功",
        "机器人会改用内置动作。请工程师检查模型文件。",
        RETRY,
        CALL_HELP,
    ),
    _r(
        r"takeover_active",
        "Q-002",
        "info",
        "工程师正在远程操作",
        "远程操作结束后再下任务。",
    ),
    # 地面 / 人群 / 换层：与下方一组的编号统一（E-NAV-005 地面、E-NAV-006 换层、E-NAV-007 人群）；
    # 这里只保留下方规则覆盖不到的旧原因写法
    _r(
        r"terrain: |门槛|台阶",
        "E-NAV-005",
        "warning",
        "前面地面有台阶或门槛，过不去",
        "机器人只能在平地上走（门槛不超过 1.5 cm）。请换一条路线，或在门槛处放一块斜坡板。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"crowded",
        "E-NAV-007",
        "info",
        "人太多，机器人在等",
        "周围人比较多，机器人会停下等一等。给它让出一条路就会继续。",
    ),
    _r(
        r"(?<!floor_)transition: |换层",
        "E-NAV-006",
        "warning",
        "需要换楼层",
        "请按提示帮机器人乘电梯或把它搬到另一层，放好后说“到了”或在控制台点“已到达”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"没有空闲的手臂",
        "E-MAN-007",
        "warning",
        "两只手都占着",
        "机器人手里已经有东西了。先让它把手里的东西放下，再下达新任务。",
        CANCEL,
    ),
    # ---- 材质 / 尺寸 / 负载（能力盘点 2026-09-29）
    _r(
        r"ungraspable: material_transparent",
        "E-MAN-010",
        "warning",
        "这个东西是透明的，机器人看不准",
        "透明的杯子、瓶子深度相机测不准，硬抓容易碰倒。请换一个不透明的容器，或者手动拿。",
        CANCEL,
    ),
    _r(
        r"ungraspable: too_wide_for_gripper|too_small_for_bimanual|too_large_for_bimanual",
        "E-MAN-011",
        "warning",
        "这个东西的大小不合适",
        "物体太宽，一只手夹不住；或者大小不适合两只手一起搬。请换一个大小合适的东西。",
        CANCEL,
    ),
    _r(
        r"ungraspable: too_thin_for_gripper|ungraspable: too_small_to_assess",
        "E-MAN-012",
        "warning",
        "这个东西太薄太小，抓不起来",
        "纸片、硬币这类很薄的东西夹爪夹不住。请换一个稍大的东西，或者手动拿。",
        CANCEL,
    ),
    _r(
        r"too_heavy|payload_exceeded",
        "E-MAN-013",
        "warning",
        "太重了，拿不动",
        "超过了手臂的安全负载，机器人已经放下。请换轻一点的东西（比装满水的马克杯更轻）。",
        CANCEL,
    ),
    _r(
        r"bimanual_slip",
        "E-MAN-014",
        "warning",
        "两只手没夹稳",
        "大件在抬起时滑脱了。把它摆正（长边朝向机器人）、周围留出空间后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    # ---- 可动部件 / 按钮
    _r(
        r"stalled: ",
        "E-MAN-015",
        "warning",
        "拉不动",
        "抽屉或柜门卡住了（可能锁着或被东西挡住）。机器人已经松手，请检查后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"press_failed",
        "E-MAN-016",
        "warning",
        "按钮没按下去",
        "机器人没能按到按钮。确认按钮位置没变、前面没有遮挡，然后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"(open_part|press_button): not_found",
        "E-MAN-017",
        "warning",
        "不认识这个抽屉 / 门 / 按钮",
        "它还没有在机器人里登记。请管理员在导航配置 world.parts 中添加它的位置。",
        CANCEL,
    ),
    # ---- 远程接管 / 楼层 / 地面
    _r(
        r"takeover_active",
        "Q-002",
        "info",
        "工程师正在远程操作",
        "远程操作结束后机器人会继续接受任务。",
    ),
    _r(
        r"floor_transition",
        "E-NAV-006",
        "warning",
        "需要人帮忙换楼层",
        "机器人不能自己上下楼。请按提示帮它坐电梯或把它搬到另一层，放好后回答“到了”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"terrain_blocked|cliff_detected",
        "E-NAV-005",
        "warning",
        "前面地面不平，过不去",
        "前方有台阶、楼梯口或较高的门槛。机器人已停下，请清理通道或换一条路线。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"crowd_waiting",
        "E-NAV-007",
        "info",
        "周围人太多，正在等",
        "机器人在等人让出通道，人少了会自动继续。",
    ),
    # ---- 导航
    _r(
        r"no_path_after_block|blocked",
        "E-NAV-001",
        "warning",
        "路被挡住了",
        "去目的地的路上有障碍物，绕不过去。清理通道（至少留 60 cm 宽）后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"navigate_to: no_path",
        "E-NAV-002",
        "warning",
        "找不到去那里的路",
        "目的地可能被家具挡住，或者机器人的位置估计有误。先点击“重新定位”，再点击“重试”。",
        RELOCALIZE,
        RETRY,
    ),
    _r(
        r"navigate_to: timeout|go_home: timeout",
        "E-NAV-003",
        "warning",
        "走了太久没有到达",
        "机器人在路上耽误太久（可能反复礼让行人或被卡住）。检查它周围后点击“重试”。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"ConfigError: .*地点|未知地点|unknown place",
        "E-NAV-004",
        "warning",
        "不认识这个地点",
        "这个地点还没有在地图上命名。用控制台里列出的地点名，或者请管理员先添加这个地点。",
        CANCEL,
    ),
    # ---- 定位（健康警告）
    _r(
        # 导航器因定位丢失停车超时（加固 H2）与健康监控的"定位丢失"是同一件事，给同一个码
        r"localization: 定位丢失|localization_lost",
        "E-LOC-003",
        "critical",
        "机器人不确定自己在哪里，已停下",
        "定位误差变大（可能打滑、被搬动或环境变化很大）。把机器人推到充电桩或已命名地点附近，点击“重新定位”。",
        RELOCALIZE,
        RESET,
    ),
    _r(
        r"^cancelled",
        "Q-001",
        "info",
        "任务已取消",
        "机器人已停下；如果手里拿着东西，已经放回拿起的地方。",
    ),
    _r(
        r"precondition_failed",
        "E-SYS-004",
        "warning",
        "执行中发现情况变了",
        "要操作的东西或目标已经不在原处。确认后重新下达指令。",
        RETRY,
        CANCEL,
    ),
    _r(
        r"^localization:|扫描匹配得分",
        "E-LOC-002",
        "warning",
        "定位不太确定",
        "机器人对自己的位置把握不大（环境变化较大时常见）。如果它走偏了，点击“重新定位”。",
        RELOCALIZE,
    ),
    # ---- 设备
    _r(
        r"camera:",
        "E-DEV-001",
        "critical",
        "相机没有画面",
        "检查头部相机的 USB 线是否插好，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"lidar|激光|collision_monitor:stale",
        "E-DEV-002",
        "critical",
        "激光雷达没有数据",
        "检查激光雷达是否在转、USB 线是否插好，确认上面没有遮挡物，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"^base: |底盘|^(task_exception: )?HardwareError: .*下位机",
        "E-DEV-003",
        "critical",
        "底盘异常",
        "底盘没有响应或报告了故障（电机、急停或通信）。检查底盘电源和急停按钮，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"^imu: ",
        "E-DEV-007",
        "warning",
        "陀螺仪没有数据",
        "机器人还能走，但转弯和在地毯上时位置更容易估偏。检查 IMU 的数据线，空闲时点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"arm:\S+: .*(温度|temp)",
        "E-DEV-005",
        "critical",
        "手臂电机过热",
        "让机器人休息 10 分钟再用。经常出现说明负载太重或动作太频繁，请联系工程师。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"arm:\S+: .*(电压|voltage)",
        "E-DEV-006",
        "critical",
        "手臂供电电压异常",
        "检查手臂电源线和电池电量，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"arm:",
        "E-DEV-004",
        "critical",
        "手臂没有响应",
        "检查手臂的数据线和电源，然后点击“复位”。",
        RESET,
        CALL_HELP,
    ),
    # ---- 控制 / 软件
    _r(
        # 迭代 v48：导航配置文件在服务启动后被修改（不热加载）
        r"^config: 导航配置已修改但未生效",
        "E-SYS-007",
        "warning",
        "配置改了，但还没生效",
        "导航配置文件在机器人启动后被修改过。机器人仍按旧配置运行；在空闲时重启服务，新配置才会生效。",
        CALL_HELP,
    ),
    _r(
        # 迭代 v8：运行中挂载与装配清单不一致（有模块被替换 / 摘除）
        r"^assembly: ",
        "E-SYS-006",
        "warning",
        "运行中的配置和启动时不一致",
        "有功能在运行中被关闭或替换了（例如碰撞监控）。机器人仍在工作，但与验证过的配置不同。请联系工程师确认，必要时重启服务。",
        CALL_HELP,
    ),
    _r(
        r"stale_action|(^|: )timeout$",
        "E-SYS-001",
        "warning",
        "动作没有按时完成",
        "机器人的动作被中断了（可能计算太忙）。点击“重试”；频繁出现请联系工程师。",
        RETRY,
        CALL_HELP,
    ),
    _r(
        r"^task_exception",
        "E-SYS-002",
        "critical",
        "执行任务时出现内部错误",
        "机器人已停止。点击“复位”后可以继续使用；请导出诊断包发给工程师。",
        RESET,
        CALL_HELP,
    ),
    _r(
        r"skill_not_implemented",
        "E-SYS-003",
        "warning",
        "这台机器人还不会做这个动作",
        "这条指令需要的能力还没有安装。换一条指令，或联系工程师升级。",
        CANCEL,
    ),
)

_FALLBACK = _Rule(
    re.compile(".*"),
    "E-SYS-999",
    "warning",
    "出了一点问题",
    "请点击“重试”。如果还不行，导出诊断包并联系工程师（附上下方的详细信息）。",
    (RETRY, CALL_HELP),
)


def explain(reason: str) -> Explanation:
    """把内部原因字符串翻译成用户能看懂的解释。任何输入都有返回值（兜底 `E-SYS-999`）。"""
    text = str(reason or "").strip()
    rule = next((r for r in _RULES if r.pattern.search(text)), _FALLBACK)
    return Explanation(rule.code, rule.severity, rule.title, rule.advice, rule.actions, text)


def catalog() -> list[dict[str, object]]:
    """全部错误码（给控制台 / 文档用），按码排序去重。"""
    seen: dict[str, dict[str, object]] = {}
    for r in (*_RULES, _FALLBACK):
        seen.setdefault(
            r.code,
            {
                "code": r.code,
                "severity": r.severity,
                "title": r.title,
                "advice": r.advice,
                "actions": list(r.actions),
            },
        )
    return [seen[k] for k in sorted(seen)]
