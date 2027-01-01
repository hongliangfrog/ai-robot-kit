"""产品待办 2026-09-29 的 HTTP 路由（`http_api` 在自身路由未命中时调用；权限由 `accounts.PERMISSIONS` 统一检查）。

| 方法 | 路径 | 角色 | 说明 |
|---|---|---|---|
| GET | /interrupted | user | 上次异常中断的任务（断电 / 崩溃） |
| POST | /interrupted `{"action": dismiss|redo|put_down}` | operator | 处理中断 |
| GET / POST / DELETE | /zones[/<id>] | viewer / operator | 禁行 / 慢行 / 隐私区 |
| GET / POST | /privacy `{"mode"}` | user / operator | 隐私模式 |
| POST | /privacy/export | admin | 导出个人数据（zip 路径） |
| POST | /privacy/delete `{"confirm": "DELETE"}` | admin | 删除个人数据 |
| GET | /resources | operator | 主机资源 |
| POST | /retention/run | admin | 立即按保留策略清理 |
| GET | /energy | operator | 能耗模型参数 |
| GET | /config/history · /config/<版本> | admin | 配置快照 |
| POST | /teach/start `{"name"}` · /teach/capture · /teach/finish | operator | 教新物体 |
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

Resp = tuple[int, Any]


def _off(what: str) -> Resp:
    return 404, {"error": "not_enabled", "detail": f"{what}未启用"}


def handle_get(service: Any, path: str, q: Mapping[str, list[str]]) -> Resp | None:
    if path == "/audit/verify":
        if service.audit is None:
            return _off("审计日志")
        ok, msg = service.audit.verify()
        return 200, {"ok": ok, "detail": msg}
    if path == "/audit/export":
        if service.audit is None:
            return _off("审计日志")
        since = float(q.get("since", ["0"])[0] or 0)
        return 200, {"csv": service.audit.export_csv(since, actor=q.get("actor", [""])[0])}
    if path == "/reports/sla":
        import time as _t

        from emb_apps.reports import compute

        days = float(q.get("days", ["30"])[0] or 30)
        end = _t.time()
        rep = compute(list(service.events), end - days * 86400, end)
        return 200, rep.to_dict()
    if path == "/integrations":
        ig = service.integrations
        if ig is None:
            return _off("集成")
        return 200, {
            "subscriptions": [
                {"id": s.id, "url": s.url, "events": list(s.events), "active": s.active}
                for s in ig.subs.values()
            ],
            "sent": ig.sent,
            "dead_letters": len(ig.dead),
        }
    if path == "/interrupted":
        rec = service.interrupted
        return 200, None if rec is None else rec.to_dict()
    if path == "/zones":
        if service.zones is None:
            return _off("区域")
        return 200, [z.__dict__ for z in service.zones.zones.values()]
    if path == "/privacy":
        if service.privacy is None:
            return _off("隐私")
        return 200, {"mode": service.privacy.mode}
    if path == "/resources":
        if service.resources is None:
            return _off("资源监控")
        service.resources.check()
        return 200, service.resources.last
    if path == "/energy":
        if service.energy is None:
            return _off("能耗模型")
        e = service.energy
        return 200, {
            "idle_pct_per_h": round(float(e.theta[0]) * 3600, 3),
            "pct_per_m": round(float(e.theta[1]), 4),
            "pct_per_manipulation": round(float(e.theta[2]), 4),
            "samples": e.samples,
        }
    if path == "/config/history":
        if service.config_store is None:
            return _off("配置快照")
        return 200, service.config_store.history()[-100:]
    if path.startswith("/config/") and service.config_store is not None:
        try:
            return 200, service.config_store.get(path.rsplit("/", 1)[-1])
        except (KeyError, ValueError):
            return 404, {"error": "not_found"}
    return None


def handle_post(service: Any, path: str, body: Mapping[str, Any], user: str) -> Resp | None:
    if path == "/integrations/redeliver":
        if service.integrations is None:
            return _off("集成")
        return 200, {"requeued": service.integrations.redeliver_dead()}
    if path == "/interrupted":
        return 200, service.resolve_interrupted(str(body.get("action", "dismiss")))
    if path == "/zones":
        if service.zones is None:
            return _off("区域")
        from emb_apps.nav_awareness import attach_zones
        from emb_mapping.zones import Zone

        z = Zone(
            str(body.get("id") or uuid.uuid4().hex[:8]),
            str(body["kind"]),
            [(float(a), float(b)) for a, b in body["polygon"]],
            str(body.get("name", "")),
            float(body.get("speed_scale", 0.4)),
            bool(body.get("enabled", True)),
        )
        service.zones.add(z)
        attach_zones(service.agent, service.zones)
        service._event("zones_changed", id=z.id, kind=z.kind, by=user)
        return 201, z.__dict__
    if path == "/privacy":
        if service.privacy is None:
            return _off("隐私")
        service.privacy.set_mode(str(body.get("mode", "normal")))
        return 200, {"mode": service.privacy.mode}
    if path == "/privacy/export":
        from emb_apps.privacy import export_personal_data

        d = service.product_data_dir
        p = export_personal_data(
            d,
            d / "exports" / f"personal_{uuid.uuid4().hex[:6]}.zip",
            bool(body.get("include_images", False)),
        )
        return 200, {"path": str(p)}
    if path == "/privacy/delete":
        if body.get("confirm") != "DELETE":
            return 400, {"error": "confirm_required", "detail": '请求体需要 {"confirm": "DELETE"}'}
        from emb_apps.privacy import delete_personal_data

        removed = delete_personal_data(
            service.product_data_dir, lambda e: service._event("audit", by=user, **e)
        )
        return 200, {"removed": len(removed)}
    if path == "/retention/run":
        fn = getattr(service, "retention_cleanup", None)
        if fn is None:
            return _off("日志清理")
        fn()
        return 200, {"ok": True}
    if path.startswith("/teach/"):
        t = service.teach
        if t is None:
            return _off("教物体")
        step = path.rsplit("/", 1)[-1]
        if step == "start":
            t.start(str(body.get("name", "")))
            return 200, {"ok": True, "name": t.name}
        if step == "capture":
            obs = service.agent.session.robot.read_observation()
            ok, msg = t.capture(obs.images["head"])
            return (200 if ok else 409), {"ok": ok, "detail": msg, "samples": len(t.samples)}
        if step == "finish":
            name = t.name
            g = getattr(service.agent, "generalist", None)
            save = service.product_data_dir / "perception" / "taught_objects.yaml"
            ok, msg = t.finish(save)
            if ok and g is not None:
                _register_category(g, name, [str(a) for a in body.get("aliases", ())])
            return (200 if ok else 409), {"ok": ok, "detail": msg}
    return None


def _register_category(g: Any, name: str, aliases: list[str]) -> None:
    """词表新增类别（Vocabulary 是冻结数据类：替换成新实例）。"""
    from dataclasses import replace

    v = g.compiler.vocab
    cats = dict(v.categories)
    cats[name] = name
    for a in aliases:
        if a.strip():
            cats[a.strip()] = name
    g.compiler.vocab = replace(v, categories=cats)
    vocab = tuple(sorted(set(cats.values())))
    if hasattr(g.detector, "vocabulary"):
        g.detector.vocabulary = vocab
