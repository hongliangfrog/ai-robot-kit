"""多语言（产品待办 P10）：错误码说明、播报、向导提示的中英双语。

- 错误码：`explain()` 输出中文；`localize_explanation(ex, "en")` 按错误码查英文表，没有翻译时保留中文；
- 播报短句：`t(key, lang, **fields)`；
- 用户语言：账号属性或请求头 `Accept-Language`（`pick_lang`）。

新增错误码时补英文（`test_apps_product_gap.py` 检查所有错误码都有英文）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LANGS = ("zh", "en")

EN_ERRORS: dict[str, tuple[str, str]] = {
    "OK-000": ("Done", ""),
    "Q-000": (
        "Please confirm",
        "The robot is not sure which one you mean. Please choose in the console.",
    ),
    "Q-001": ("Task cancelled", "The robot stopped and put back anything it was holding."),
    "Q-002": (
        "Remote operation in progress",
        "The robot will accept tasks again when remote control ends.",
    ),
    "E-CMD-001": ("No instruction", "Please say what to do, e.g. 'put the red cube in the bowl'."),
    "E-CMD-002": ("Instruction not understood", "Try saying what to take and where to put it."),
    "E-CMD-003": (
        "Unknown object or place",
        "Describe it by color, size, or which table it is on.",
    ),
    "E-SAF-001": ("Emergency stop", "Make sure the area is clear, then press Reset."),
    "E-SAF-002": (
        "Arm safety stop",
        "An arm motion exceeded safety limits. Clear the area and press Reset.",
    ),
    "E-DEV-007": (
        "Gyroscope has no data",
        "The robot can still move, but heading drifts more on turns and carpets. Check the IMU cable.",
    ),
    "E-SAF-004": (
        "Wrist force too high, stopped",
        "The arm pressed on or got caught on something. Make sure nothing is pinched, then press Reset.",
    ),
    "E-MAN-018": (
        "This action needs a force sensor",
        "Wiping or insertion needs force sensing, which this robot does not have.",
    ),
    "E-SAF-003": ("Shutting down", "The robot stopped safely. Restart the service to continue."),
    "E-BOOT-001": (
        "Self-check failed",
        "A device is not working. Check cables and power, then press Reset.",
    ),
    "E-BOOT-002": ("Startup error", "Press Reset. If it keeps failing, export diagnostics."),
    "E-LOC-001": (
        "Robot is lost",
        "Push the robot near the charger or a named place, then press Relocalize.",
    ),
    "E-LOC-002": ("Localization uncertain", "If the robot drifts, press Relocalize."),
    "E-LOC-003": ("Lost, stopped", "Push it near a known place and press Relocalize."),
    "E-PWR-001": ("Battery low", "Put the robot on the charger, then press Reset above 30%."),
    "E-PWR-002": ("Not on charger", "Check the dock power and contacts."),
    "E-PWR-003": ("Auto-charging failed", "Push the robot onto the charger, then press Reset."),
    "E-MAN-001": ("Object not found", "Make sure it is on the table and not hidden, then Retry."),
    "E-MAN-002": ("Grasp missed", "Move the object to the middle of the table, then Retry."),
    "E-MAN-003": ("Dropped on the way", "Put it back and Retry."),
    "E-MAN-004": ("Nothing in hand", "Check the object and give the full instruction again."),
    "E-MAN-005": (
        "Target not found",
        "Put the target (e.g. the bowl) in its usual place and Retry.",
    ),
    "E-MAN-006": ("Out of reach", "Move the object 10-20 cm from the table edge and Retry."),
    "E-MAN-007": ("Both hands busy", "Let the robot put down what it holds first."),
    "E-MAN-008": ("Unknown surface", "Ask an admin to register this surface."),
    "E-MAN-010": (
        "Transparent object",
        "Transparent items cannot be seen reliably. Use an opaque container.",
    ),
    "E-MAN-011": ("Wrong size", "The object is too wide for one hand or unsuitable for two."),
    "E-MAN-012": ("Too thin or small", "Very thin items cannot be gripped."),
    "E-MAN-013": ("Too heavy", "Above the arm's safe payload. Use something lighter."),
    "E-MAN-014": (
        "Two-hand grip slipped",
        "Straighten the object with its long side facing the robot.",
    ),
    "E-MAN-015": ("Stuck", "The drawer or door is stuck. Check it, then Retry."),
    "E-MAN-016": ("Button not pressed", "Make sure the button is unobstructed, then Retry."),
    "E-MAN-017": ("Unknown drawer, door or button", "Ask an admin to register it."),
    "E-NAV-001": ("Path blocked", "Clear a 60 cm wide path, then Retry."),
    "E-NAV-002": ("No route", "Press Relocalize, then Retry."),
    "E-NAV-003": ("Took too long", "Check around the robot, then Retry."),
    "E-NAV-004": ("Unknown place", "Use a place name from the console list."),
    "E-NAV-005": (
        "Uneven floor ahead",
        "A step or high threshold is ahead. Clear the path or choose another route.",
    ),
    "E-NAV-006": (
        "Needs help changing floors",
        "Help the robot take the elevator, then answer 'arrived'.",
    ),
    "E-NAV-007": ("Waiting for people", "The robot will continue when the way is clear."),
    "E-DEV-001": ("Camera has no image", "Check the head camera cable, then Reset."),
    "E-DEV-002": ("Lidar has no data", "Check the lidar spins and its cable, then Reset."),
    "E-DEV-003": ("Base fault", "Check base power and e-stop, then Reset."),
    "E-DEV-004": ("Arm not responding", "Check arm cable and power, then Reset."),
    "E-DEV-005": ("Arm motor overheated", "Let the robot rest 10 minutes."),
    "E-DEV-006": ("Arm voltage abnormal", "Check arm power and battery."),
    "E-SYS-001": ("Motion not completed in time", "Retry. Contact support if frequent."),
    "E-SYS-002": ("Internal error", "Press Reset and export diagnostics."),
    "E-SYS-003": ("Skill not installed", "Try another instruction or upgrade."),
    "E-SYS-004": ("Situation changed", "The object or target moved. Give the instruction again."),
    "E-SYS-005": (
        "Learned model failed to load",
        "The robot falls back to built-in motions. Ask an engineer to check the model file.",
    ),
    "E-SYS-006": (
        "Running configuration changed",
        "A feature was switched off or replaced while running. Ask an engineer to check; restart if needed.",
    ),
    "E-SYS-007": (
        "Configuration changed but not applied",
        "A navigation config file was edited after start-up. Restart the service when idle to apply it.",
    ),
    "E-SYS-999": ("Something went wrong", "Retry. If it persists, export diagnostics."),
}

PHRASES: dict[str, dict[str, str]] = {
    "done": {"zh": "好了", "en": "Done"},
    "done_with": {"zh": "好了，{text}", "en": "Done. {text}"},
    "here": {"zh": "我在", "en": "I'm here"},
    "ok_option": {"zh": "好的，{label}", "en": "OK, {label}"},
    "option": {"zh": "第{i}个，{label}", "en": "option {i}, {label}"},
    "something_wrong": {"zh": "出了点问题", "en": "something went wrong"},
    "hand_away": {"zh": "请把手从我的手臂旁边拿开", "en": "Please keep your hand away from my arm"},
    "failed": {"zh": "没做成：{title}。{advice}", "en": "Could not finish: {title}. {advice}"},
    "received": {"zh": "收到", "en": "Got it"},
    "not_understood": {
        "zh": "没听懂，换个说法试试",
        "en": "Sorry, I didn't understand. Please rephrase.",
    },
    "stopped": {"zh": "已停止", "en": "Stopped"},
    "confirm": {"zh": "要{action}吗？", "en": "Should I {action}?"},
    "plan": {"zh": "我先{first}，然后{rest}", "en": "First I'll {first}, then {rest}"},
    "excuse_me": {"zh": "不好意思，借过一下", "en": "Excuse me, coming through"},
    "remote": {"zh": "工程师正在远程操作，请注意", "en": "An engineer is operating me remotely"},
}


class _Safe(dict):  # type: ignore[type-arg]
    def __missing__(self, k: str) -> str:
        return ""


def t(key: str, lang: str = "zh", **fields: Any) -> str:
    p = PHRASES.get(key, {})
    s = p.get(lang) or p.get("zh") or key
    return s.format_map(_Safe(fields))


def pick_lang(accept_language: str | None, default: str = "zh") -> str:
    if not accept_language:
        return default
    for part in accept_language.split(","):
        code = part.split(";")[0].strip().lower()[:2]
        if code in LANGS:
            return code
    return default


def localize_explanation(ex: Mapping[str, Any], lang: str) -> dict[str, Any]:
    d = dict(ex)
    if lang == "en" and str(d.get("code")) in EN_ERRORS:
        d["title"], d["advice"] = EN_ERRORS[str(d["code"])]
    return d


def localize_tree(obj: Any, lang: str) -> Any:
    """递归翻译响应里所有"解释"对象（含 code + title + advice 的字典）。中文时原样返回。"""
    if lang == "zh":
        return obj
    if isinstance(obj, Mapping):
        if "code" in obj and "title" in obj and "advice" in obj:
            return localize_explanation(obj, lang)
        return {k: localize_tree(v, lang) for k, v in obj.items()}
    if isinstance(obj, list):
        return [localize_tree(v, lang) for v in obj]
    return obj
