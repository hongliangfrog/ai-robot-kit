"""放置后视觉确认与转身停靠（ADR-0030）：用合成的 RGB-D 帧 / 假底盘，不起仿真。

- 放置确认：物体与容器并成一个连通域时按颜色像素定位；在容器外 → missed_target；看不到 → place_unverified（可放行）；
- 转身停靠：转后目标正好落在手臂正前方 forward_m 处；转角超过上限或目标太近时不适用。
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from emb_apps.humanoid import HumanoidAgent, RobotFrames
from emb_core.interfaces import SkillResult, SkillStatus
from emb_core.types import Pose2D

RED, BLUE = (200, 30, 30), (40, 80, 200)


def _proto(label: str, rgb: tuple[int, int, int]) -> Any:
    from emb_mapping.rgbd_detector import Prototype, color_histogram, rgb_to_hsv

    h = color_histogram(rgb_to_hsv(np.full((4, 4, 3), rgb, np.uint8)))
    return Prototype(label, h, np.array([0.03, 0.03, 0.03]), 0.03, 1.0)


class _Map:
    def __init__(self, box: list[float] | None) -> None:
        self.box = box
        self.forgotten: list[str] = []

    def forget(self, label: str) -> int:
        self.forgotten.append(label)
        return 0


def _verify_agent(dets: list[Any], frame: Any, box_before: list[float] | None) -> SimpleNamespace:
    """相机在世界原点、光轴朝 +z（T = 单位阵）；检测器每帧返回同样的结果。"""
    from emb_core.geometry import Transform

    log: list[str] = []
    detector = SimpleNamespace(
        detect=lambda f: list(dets),
        catalog=SimpleNamespace(prototypes=[_proto("cube", RED), _proto("bowl", BLUE)]),
    )
    clock = SimpleNamespace(now_s=lambda: 0.0, sleep_until_s=lambda t: None)
    robot = SimpleNamespace(
        read_observation=lambda: SimpleNamespace(images={"head": frame}, stamp_s=0.0)
    )
    a = SimpleNamespace(
        place_verify={
            "enabled": 1.0,
            "radius_m": 0.06,
            "frames": 2.0,
            "unseen_fails": 1.0,
            "min_pixels": 5.0,
        },
        manip=SimpleNamespace(stow=lambda: SkillResult(SkillStatus.SUCCEEDED, "ok")),
        object_map=_Map(box_before),
        detector=detector,
        perception_cfg={},
        session=SimpleNamespace(robot=robot, clock=clock),
        T_world_cam=lambda: Transform.identity(),
        log=log,
        say=log.append,
    )
    a.locate = lambda label: (
        None if label != "bowl" or a.object_map.box is None else np.asarray(a.object_map.box, float)
    )
    return a


def _scene(cube_px: tuple[int, int] | None, merged: bool) -> tuple[Any, list[Any]]:
    """40×40 像素、深度 1 m、f = 100 px：1 像素 ≈ 1 cm。碗是中心 (20, 20) 的 12×12 蓝块。"""
    from emb_core.interfaces import Detection
    from emb_core.types import CameraFrame, CameraIntrinsics

    color = np.full((40, 40, 3), 128, np.uint8)
    color[14:26, 14:26] = BLUE
    bowl = np.zeros((40, 40), bool)
    bowl[14:26, 14:26] = True
    dets = []
    if cube_px is not None:
        u, v = cube_px
        color[v - 2 : v + 2, u - 2 : u + 2] = RED
        cube = np.zeros((40, 40), bool)
        cube[v - 2 : v + 2, u - 2 : u + 2] = True
        if merged:
            bowl |= cube
        else:
            dets.append(Detection("cube", 0.9, (u - 2, v - 2, u + 2, v + 2), mask=cube))
    dets.append(Detection("bowl", 0.9, (14, 14, 26, 26), mask=bowl))
    frame = CameraFrame(
        color,
        0.0,
        "head",
        np.ones((40, 40), np.float32),
        CameraIntrinsics(40, 40, 100, 100, 20, 20),
    )
    return frame, dets


BOX = [0.005, 0.005, 1.0]  # 放置前估计的碗中心（像素 (20.5, 20.5) 反投影）
OK = SkillResult(SkillStatus.SUCCEEDED, "done", 1.0, {"object": "cube", "arm": "arm"})


def test_cube_merged_into_bowl_blob_is_located_by_color() -> None:
    frame, dets = _scene((22, 21), merged=True)
    a = _verify_agent(dets, frame, BOX)
    r = HumanoidAgent._verify_place(a, "cube", "bowl", OK)
    assert r.ok and r.info["verified"] is True and r.info["place_offset_m"] < 0.03
    assert a.object_map.forgotten == ["cube"]  # 只认放下之后的新观测


def test_cube_touching_rim_outside_fails_even_when_blobs_merge() -> None:
    frame, dets = _scene((30, 20), merged=True)  # 碗外沿外 4 cm，与碗并成一个连通域
    a = _verify_agent(dets, frame, BOX)
    r = HumanoidAgent._verify_place(a, "cube", "bowl", OK)
    assert not r.ok and r.reason == "missed_target" and r.info["place_offset_m"] > 0.06
    assert "距 bowl 中心" in a.log[-1]


def test_separately_detected_cube_and_unseen_cube() -> None:
    frame, dets = _scene((36, 36), merged=False)
    r = HumanoidAgent._verify_place(_verify_agent(dets, frame, BOX), "cube", "bowl", OK)
    assert not r.ok and r.reason == "missed_target"
    frame, dets = _scene(None, merged=False)
    a = _verify_agent(dets, frame, BOX)
    r = HumanoidAgent._verify_place(a, "cube", "bowl", OK)
    assert not r.ok and r.reason == "place_unverified: cube_not_seen"
    a.place_verify["unseen_fails"] = 0.0
    r = HumanoidAgent._verify_place(a, "cube", "bowl", OK)
    assert r.ok and r.info["verified"] is False


class _BaseMove:
    def __init__(self, pose: list[Pose2D]) -> None:
        self.pose, self.args = pose, None

    def execute(self, args: dict[str, float]) -> SkillResult:
        self.args = dict(args)
        self.pose[0] = self.pose[0].compose(Pose2D(args["dx_m"], args["dy_m"], args["dyaw_rad"]))
        return SkillResult(SkillStatus.SUCCEEDED, "reached", 1.0, {"error_m": 0.0})


def _dock_agent(start: Pose2D, mount_y: float = -0.16) -> tuple[SimpleNamespace, list[Pose2D]]:
    pose = [start]
    ext = np.eye(4)
    ext[:3, 3] = [0.10, mount_y, 0.84]
    log: list[str] = []
    a = SimpleNamespace(
        dock_cfg={
            "forward_m": 0.22,
            "forward_tol_m": 0.05,
            "lateral_tol_m": 0.07,
            "max_move_m": 0.4,
            "min_clearance_m": 0.04,
            "rotate_lateral": 1.0,
            "rotate_max_rad": 0.8,
        },
        frames=RobotFrames({"arm": ext}, lambda: pose[0]),
        navigator=SimpleNamespace(scan=None),
        base_move=_BaseMove(pose),
        say=log.append,
        log=log,
    )
    return a, pose


def test_rotation_puts_target_in_front_of_the_arm() -> None:
    for start in (Pose2D(0.0, 0.0, 0.0), Pose2D(2.0, 8.0, 1.5708)):
        a, pose = _dock_agent(start)
        # 目标在底盘左前方：手臂（右侧）要横移 ~0.3 m 才够得着
        T = a.frames.T_map_chassis()
        p_world = (T @ np.array([0.42, 0.12, 0.80, 1.0]))[:3]
        r = HumanoidAgent._dock_by_rotation(a, "arm", p_world)
        assert r is not None and r.ok
        assert a.base_move.args["dyaw_rad"] > 0  # 向左转
        p_arm = (np.linalg.inv(a.frames.T_map("arm")) @ np.append(p_world, 1.0))[:3]
        assert abs(p_arm[1]) < 1e-9 and abs(p_arm[0] - 0.22) < 1e-9


def test_rotation_not_used_when_angle_too_large_or_target_too_close() -> None:
    a, _ = _dock_agent(Pose2D(0.0, 0.0, 0.0))
    assert (
        HumanoidAgent._dock_by_rotation(a, "arm", np.array([-0.3, 0.4, 0.8])) is None
    )  # 身后：转角 > 0.8 rad
    assert (
        HumanoidAgent._dock_by_rotation(a, "arm", np.array([0.05, -0.1, 0.8])) is None
    )  # 比臂基座偏置还近
    assert a.base_move.args is None
    assert math.isfinite(a.dock_cfg["forward_m"])


def test_dock_translates_when_room_allows_and_rotates_when_blocked() -> None:
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    for left_room, expect_rot in ((2.0, False), (0.30, True)):
        a, _ = _dock_agent(Pose2D(0.0, 0.0, 0.0))
        # 左侧（+y）离边缘 left_room − 半径；其余方向空旷
        ranges = np.where(np.abs(angles - math.pi / 2) < 0.5, left_room, 3.0)
        a.navigator = SimpleNamespace(
            scan=lambda r=ranges: (angles, r), config=SimpleNamespace(robot_radius_m=0.25)
        )
        a._dock_by_rotation = lambda arm, p, a=a: HumanoidAgent._dock_by_rotation(a, arm, p)
        p_world = np.array([0.42, 0.12, 0.80])  # 臂基座系横向 +0.28 m
        r = HumanoidAgent.dock(a, "arm", p_world)
        assert r is not None and r.ok
        assert (abs(a.base_move.args["dyaw_rad"]) > 0.1) is expect_rot, a.base_move.args
