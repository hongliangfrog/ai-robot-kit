"""声明式配置校验（差距 G9）：启动前拒绝非法配置，错误信息带完整路径。

零依赖的最小 JSON-Schema 子集：

    S = {"type": "object", "required": ["surfaces"], "properties": {
        "surfaces": {"type": "object", "values": {
            "type": "object", "required": ["bounds_xy_m", "z_m", "place"],
            "properties": {
                "bounds_xy_m": {"type": "array", "items": {"type": "number"}, "min_items": 4, "max_items": 4},
                "z_m": {"type": "number", "minimum": 0.1, "maximum": 1.6},
                "place": {"type": "string", "min_length": 1},
                "names": {"type": "array", "items": {"type": "string"}},
            }}}}}
    errors = validate(cfg, S)      # ["world.surfaces.table.z_m: 应 ≤ 1.6，实际 2.0", ...]

支持：type（object / array / string / number / integer / boolean / null，可为列表）、required、properties、
values（字典的值 schema）、additional（是否允许未声明的键，默认允许）、items、min_items / max_items、
minimum / maximum、enum、min_length、check（自定义函数，返回错误文本或 None）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from emb_core.errors import ConfigError

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, Mapping),
    "array": lambda v: isinstance(v, (list, tuple)),
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: Mapping[str, Any], path: str = "") -> list[str]:
    errs: list[str] = []
    p = path or "<根>"
    t = schema.get("type")
    if t is not None:
        types = [t] if isinstance(t, str) else list(t)
        if not any(_TYPES[x](value) for x in types):
            return [f"{p}: 应为 {'/'.join(types)}，实际 {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{p}: {value!r} 不在 {list(schema['enum'])} 中")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{p}: 应 ≥ {schema['minimum']}，实际 {value}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{p}: 应 ≤ {schema['maximum']}，实际 {value}")
    if isinstance(value, str) and len(value) < int(schema.get("min_length", 0)):
        errs.append(f"{p}: 不能为空")
    if isinstance(value, Mapping):
        for k in schema.get("required", ()):
            if k not in value:
                errs.append(f"{path + '.' if path else ''}{k}: 缺少必填项")
        props = dict(schema.get("properties") or {})
        for k, v in value.items():
            sub = f"{path}.{k}" if path else str(k)
            if k in props:
                errs += validate(v, props[k], sub)
            elif "values" in schema:
                errs += validate(v, schema["values"], sub)
            elif schema.get("additional") is False:
                errs.append(f"{sub}: 未知字段")
    if isinstance(value, (list, tuple)):
        if "min_items" in schema and len(value) < schema["min_items"]:
            errs.append(f"{p}: 至少 {schema['min_items']} 项，实际 {len(value)}")
        if "max_items" in schema and len(value) > schema["max_items"]:
            errs.append(f"{p}: 至多 {schema['max_items']} 项，实际 {len(value)}")
        if "items" in schema:
            for i, v in enumerate(value):
                errs += validate(v, schema["items"], f"{p}[{i}]")
    fn = schema.get("check")
    if callable(fn) and not errs:
        msg = fn(value)
        if msg:
            errs.append(f"{p}: {msg}")
    return errs


def require(value: Any, schema: Mapping[str, Any], what: str = "配置") -> None:
    errs = validate(value, schema)
    if errs:
        raise ConfigError(f"{what}不合法：\n  " + "\n  ".join(errs))


# ---------------------------------------------------------------- 本项目的 schema


def _bounds_ok(b: Sequence[float]) -> str | None:
    return None if b[0] < b[2] and b[1] < b[3] else "应为 [xmin, ymin, xmax, ymax] 且 min < max"


POSE = {
    "type": "object",
    "required": ["x_m", "y_m"],
    "properties": {
        "x_m": {"type": "number"},
        "y_m": {"type": "number"},
        "yaw_rad": {"type": "number"},
    },
}

SURFACE = {
    "type": "object",
    "required": ["bounds_xy_m", "z_m", "place"],
    "properties": {
        "bounds_xy_m": {
            "type": "array",
            "items": {"type": "number"},
            "min_items": 4,
            "max_items": 4,
            "check": _bounds_ok,
        },
        "z_m": {"type": "number", "minimum": 0.1, "maximum": 1.6},
        "place": {"type": "string", "min_length": 1},
        "room": {"type": "string"},
        "names": {"type": "array", "items": {"type": "string", "min_length": 1}},
        "margin_m": {"type": "number", "minimum": 0.0, "maximum": 0.2},
    },
}

WORLD = {
    "type": "object",
    "properties": {
        "vocabulary": {"type": "string", "min_length": 1},
        "surfaces": {"type": "object", "values": SURFACE},
        "config": {"type": "object"},
    },
}

_OBJ = {"type": "object"}
_OFF_OR_OBJ = {"type": ["object", "boolean", "null"]}
_VEC3 = {"type": "array", "items": {"type": "number"}, "min_items": 3, "max_items": 3}

# 功能段（docs/history/integration-readiness-todo.md P1-1）：键名拼错 → 启动时报"未知字段"，而不是功能悄悄没开。
# 段内的细项多数交给各模块的 dataclass 过滤；这里严格约束的是**开关与类型选择**这些最容易写错、写错代价最高的键。
LOCAL_PLANNER = {
    "type": ["object", "null"],
    "additional": False,
    "properties": {
        "type": {"enum": ["dwa", "rpp", "mppi", "lqr", "none"]},
        "voxel": {"type": "boolean"},
        "social": {"type": "boolean"},
        "update_hz": {"type": "number", "minimum": 0.5, "maximum": 50.0},
        "window_m": {"type": "number", "minimum": 1.0, "maximum": 20.0},
        "decay_s": {"type": "number", "minimum": 0.0},
        "inflation_m": {"type": "number", "minimum": 0.0, "maximum": 3.0},
        "dwa": _OBJ,
        "rpp": _OBJ,
        "mppi": _OBJ,
        "lqr": _OBJ,
    },
}

GLOBAL_PLANNER = {
    "type": ["object", "null"],
    "properties": {
        "type": {"enum": ["grid", "hybrid_astar", "route", "dstar"]},
        "file": {"type": "string", "min_length": 1},
    },
}

VELOCITY_SMOOTHER = {
    "type": ["object", "boolean", "null"],
    "properties": {
        "max_accel": _VEC3,
        "max_decel": _VEC3,
        "max_velocity": _VEC3,
        "min_velocity": _VEC3,
        "feedback": {"enum": ["open_loop", "closed_loop", "OPEN_LOOP", "CLOSED_LOOP"]},
    },
}

COLLISION_MONITOR = {
    "type": ["object", "null"],
    "properties": {
        "min_valid_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "min_valid_frames": {"type": "integer", "minimum": 1, "maximum": 50},
        "source_timeout_s": {"type": "number", "minimum": 0.0},
        "polygons": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "action"],
                "properties": {
                    "name": {"type": "string", "min_length": 1},
                    "action": {"enum": ["stop", "slowdown", "approach", "limit"]},
                },
            },
        },
    },
}

AWARENESS = {
    "type": ["object", "boolean", "null"],
    "additional": False,
    "properties": {
        "people": {"type": "boolean"},
        "terrain": {"type": "boolean"},
        "terrain_period_s": {"type": "number", "minimum": 0.05},
        "max_step_m": {"type": "number", "minimum": 0.0, "maximum": 0.2},
        "people_config": _OBJ,
    },
}

NAV_QUALITY = {
    "type": ["object", "boolean", "null"],
    "additional": False,
    "properties": {
        "smooth": {"type": "boolean"},
        "smooth_step_m": {"type": "number", "minimum": 0.01},
        "smooth_iterations": {"type": "integer", "minimum": 0},
        "recovery": {"type": "boolean"},
        "spin_rad_s": {"type": "number", "minimum": 0.05},
        "backup_m": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "wait_s": {"type": "number", "minimum": 0.0},
        "localization_guard": {"type": "boolean"},
    },
}

MANIPULATION = {
    "type": ["object", "null"],
    "additional": False,
    "properties": {
        "arm_timing": {"enum": ["min_jerk", "topp"]},
        "trajopt": {"type": "boolean"},
        "trajectory_tolerance": {
            "type": "object",
            "additional": False,
            "properties": {
                "path": {"type": "number", "minimum": 0.0},
                "stopped_velocity": {"type": "number", "minimum": 0.0},
                "goal_time": {"type": "number", "minimum": 0.0},
            },
        },
    },
}

DOCKING = {"type": ["object", "null"], "properties": {"v_marker": {"type": "boolean"}}}

NAV_SCHEMA_VERSION = 2  # 迭代 v23：1 = 引入 schema 之前；2 = 第三轮 / 迭代 v6 ~ v7 的键
NAV_MIGRATIONS = {
    1: "版本 1 → 2：新增可选键 localization.output、collision_monitor.min_valid_ratio、ssm.min_valid_ratio；"
    "没有删除或重命名的键，加上 schema_version: 2 即可",
}

NAV = {
    "type": "object",
    "required": ["map", "places"],
    "additional": False,
    "properties": {
        "schema_version": {"type": "integer", "minimum": 1},
        # 基础段（build_agent 读取）
        "map": {
            "type": "object",
            "properties": {
                "pgm": {"type": ["string", "null"]},
                "export": {"type": ["string", "null"]},
                "bounds_xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "min_items": 4,
                    "max_items": 4,
                    "check": _bounds_ok,
                },
            },
        },
        "planner": _OBJ,
        "follower": _OBJ,
        "nav": _OBJ,
        "lidar": _OBJ,
        "localization": {
            "type": "object",
            "properties": {
                "mode": {"enum": ["scan", "odom"]},
                "output": {"enum": ["match", "guarded"]},
            },
        },
        "places": {"type": "object", "required": ["home"], "values": POSE},
        "place_targets": _OBJ,
        "grasp": _OBJ,
        "dock": _OBJ,
        # ADR-0030：放置后视觉确认（enabled / radius_m / frames / unseen_fails），缺省时用代码里的默认值
        "place_verify": _OBJ,
        "battery": _OBJ,
        "pedestrians": _OBJ,
        "world": WORLD,
        "perception": {
            "type": "object",
            "properties": {
                "mode": {"enum": ["pixel", "gt"]},
                "min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "color_correction": {"type": "object"},
                "max_width_px": {"type": "integer", "minimum": 32},
            },
        },
        "floors": _OBJ,
        # R2：房间名对照（契约 I8 rooms.json）。place 是 places 里的地点，或 null（去不了，why 说明原因）
        "rooms": {
            "type": "object",
            "values": {
                "type": "object",
                "required": ["name_zh", "place"],
                "additional": False,
                "properties": {
                    "name_zh": {"type": "string"},
                    "place": {"type": ["string", "null"]},
                    "inside": {"type": "boolean"},
                    "why": {"type": "string"},
                },
            },
        },
        # 功能段（emb_apps.assembly 挂载）
        "awareness": AWARENESS,
        "nav_quality": NAV_QUALITY,
        "local_planner": LOCAL_PLANNER,
        "global_planner": GLOBAL_PLANNER,
        "velocity_smoother": VELOCITY_SMOOTHER,
        "collision_monitor": COLLISION_MONITOR,
        "path_check": _OFF_OR_OBJ,
        "ssm": _OFF_OR_OBJ,
        "docking": DOCKING,
        "manipulation": MANIPULATION,
    },
}

# 实验配置 product 段（emb_apps.product.attach_product）：只约束顶层类型，细项由产品层各模块读取
PRODUCT = {
    "type": ["object", "null"],
    "values": {"type": ["object", "boolean", "string", "number", "array", "null"]},
}


# 迭代 v49：安全参数下限——值合法但会让保护事实上失效
MIN_STOP_ZONE_FORWARD_M = 0.1  # stop 区域前向长度下限（低于低速下的停车距离）
MAX_VALID_RATIO = 0.9  # 超过则开阔环境频繁误停
MIN_DECEL_M_S2 = 0.2  # 平滑器减速度绝对值下限（线速度两轴）
MAX_SSM_A_STOP = 3.0  # SSM 假设的制动减速度上限（轮式底盘实测通常 0.5 ~ 2 m/s²）


def safety_floor_checks(nav: Mapping[str, Any]) -> list[str]:
    """跨字段 / 物理意义检查（类型检查已通过之后调用），返回问题列表。"""
    errs: list[str] = []
    cm = nav.get("collision_monitor")
    if isinstance(cm, Mapping):
        stops = [
            p
            for p in cm.get("polygons") or []
            if isinstance(p, Mapping) and p.get("action") == "stop"
        ]
        if cm.get("polygons") and not stops:
            errs.append("collision_monitor: 没有 stop 区域（只有减速 / 限速，前方障碍时不会停车）")
        for p in stops:
            b = p.get("box")
            if (
                isinstance(b, (list, tuple))
                and len(b) == 4
                and float(b[1]) - max(0.0, float(b[0])) < MIN_STOP_ZONE_FORWARD_M
            ):
                errs.append(
                    f"collision_monitor.polygons[{p.get('name')}]: stop 区域前向长度 "
                    f"{float(b[1]) - max(0.0, float(b[0])):.2f} m < {MIN_STOP_ZONE_FORWARD_M} m（来不及停车）"
                )
        r = cm.get("min_valid_ratio")
        if isinstance(r, (int, float)) and r > MAX_VALID_RATIO:
            errs.append(
                f"collision_monitor.min_valid_ratio = {r} > {MAX_VALID_RATIO}（开阔场地会频繁误停）"
            )
    vs = nav.get("velocity_smoother")
    if isinstance(vs, Mapping) and isinstance(vs.get("max_decel"), (list, tuple)):
        d = [abs(float(x)) for x in vs["max_decel"][:2]]
        if any(x < MIN_DECEL_M_S2 for x in d):
            errs.append(
                f"velocity_smoother.max_decel 线速度分量绝对值 {d} 有小于 {MIN_DECEL_M_S2} m/s² 的（急停减速过慢）"
            )
    ssm = nav.get("ssm")
    if (
        isinstance(ssm, Mapping)
        and isinstance(ssm.get("a_stop"), (int, float))
        and ssm["a_stop"] > MAX_SSM_A_STOP
    ):
        errs.append(
            f"ssm.a_stop = {ssm['a_stop']} m/s² > {MAX_SSM_A_STOP}（高估制动能力 → 允许速度偏高；按实测填写）"
        )
    return errs


def to_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """本模块的最小 schema 方言 → 标准 JSON Schema（迭代 v34，给编辑器补全 / 校验用）。

    映射：`values` → `additionalProperties`（字典值）；`additional: False` → `additionalProperties: false`；
    `min_items` / `max_items` / `min_length` → 标准名；`check`（Python 函数）不导出。
    """
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "check":
            continue
        if k == "properties":
            out["properties"] = {pk: to_json_schema(pv) for pk, pv in dict(v).items()}
        elif k == "values":
            out["additionalProperties"] = to_json_schema(v)
        elif k == "additional":
            if v is False and "values" not in schema:
                out["additionalProperties"] = False
        elif k == "items":
            out["items"] = to_json_schema(v)
        elif k in ("min_items", "max_items", "min_length"):
            out[
                {"min_items": "minItems", "max_items": "maxItems", "min_length": "minLength"}[k]
            ] = v
        elif k == "required":
            out["required"] = list(v)
        elif k == "enum":
            out["enum"] = list(v)
        else:
            out[k] = v
    return out


def check_nav(nav: Mapping[str, Any], what: str = "导航配置") -> None:
    """启动前校验导航配置：schema（未知段报错）+ 跨字段检查。装配入口调用。"""
    ver = nav.get("schema_version", NAV_SCHEMA_VERSION)
    if isinstance(ver, int) and not isinstance(ver, bool) and ver > NAV_SCHEMA_VERSION:
        raise ConfigError(
            f"{what}的 schema_version = {ver}，当前软件只支持到 {NAV_SCHEMA_VERSION}："
            "配置来自更新的软件版本，请升级软件或使用对应版本的配置"
        )
    errs = validate(nav, NAV) + nav_cross_checks(nav)
    if not errs:  # 类型都对了才做物理意义检查（避免对错误类型再报一遍）
        errs = safety_floor_checks(nav)
    if errs:
        hint = ""
        if isinstance(ver, int) and ver < NAV_SCHEMA_VERSION:
            steps = [
                NAV_MIGRATIONS[v] for v in range(ver, NAV_SCHEMA_VERSION) if v in NAV_MIGRATIONS
            ]
            hint = f"\n  （这是 schema_version = {ver} 的旧版配置。迁移：" + "；".join(steps) + "）"
        raise ConfigError(f"{what}不合法：\n  " + "\n  ".join(errs) + hint)


def nav_cross_checks(nav: Mapping[str, Any]) -> list[str]:
    """跨字段检查：台面操作点必须是已知地点。"""
    places = set(dict(nav.get("places") or {}))
    errs = []
    for sid, s in dict((nav.get("world") or {}).get("surfaces") or {}).items():
        pl = dict(s or {}).get("place")
        if pl and pl not in places:
            errs.append(f"world.surfaces.{sid}.place: {pl!r} 不是 places 中的地点")
    for rid, r in dict(nav.get("rooms") or {}).items():
        pl = dict(r or {}).get("place")
        if pl is not None and pl not in places:
            errs.append(f"rooms.{rid}.place: {pl!r} 不是 places 中的地点")
        if pl is None and not dict(r or {}).get("why"):
            errs.append(f"rooms.{rid}: 去不了的房间要写 why（给家人的解释）")
    return errs
