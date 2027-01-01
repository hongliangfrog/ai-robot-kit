"""rclpy 桥接节点（需要系统安装 ROS 2 Humble / Jazzy 并 `source /opt/ros/<distro>/setup.bash`）。

    python -m emb_ros.node --experiment humanoid_general       # 启动服务 + 桥接

| 方向 | 话题 / 服务 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/cmd_vel` | geometry_msgs/Twist | 外部遥控 / Nav2 控制器 → `SafeBase`（安全链照常生效）；`cmd_timeout_s` 内无新指令停车 |
| 发布 | `/odom` | nav_msgs/Odometry | 底盘里程计 |
| 发布 | `/scan` | sensor_msgs/LaserScan | 激光 |
| 发布 | `/joint_states` | sensor_msgs/JointState | 全部手臂关节 |
| 发布 | `/tf` | tf2_msgs/TFMessage | odom → base_link（map → odom 由定位器给出时一并发布） |
| 发布 | `/map`（latched） | nav_msgs/OccupancyGrid | 静态地图 |
| 订阅 | `/goal_pose` | geometry_msgs/PoseStamped | 导航目标（rviz 的 2D Goal Pose）→ `Navigator.go_to`（后台线程） |

外部 `/cmd_vel` 与内部导航互斥：导航执行中收到 `/cmd_vel` → 忽略并告警（避免两个控制源打架）。
"""

from __future__ import annotations

import argparse
import threading
import time
from typing import Any

from emb_ros import convert as cv


def _fill(msg: Any, d: Any) -> Any:
    """把 convert.* 输出的嵌套字典填进 rosidl 消息对象。"""
    if isinstance(d, dict):
        for k, v in d.items():
            cur = getattr(msg, k)
            if isinstance(v, dict):
                _fill(cur, v)
            else:
                setattr(msg, k, v)
    return msg


class BridgeNode:
    def __init__(self, agent: Any, rate_hz: float = 20.0, cmd_timeout_s: float = 0.5) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
        from nav_msgs.msg import OccupancyGrid, Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState, LaserScan
        from tf2_msgs.msg import TFMessage

        self.rclpy = rclpy
        self.M = {
            "Odometry": Odometry,
            "LaserScan": LaserScan,
            "JointState": JointState,
            "TransformStamped": TransformStamped,
            "TFMessage": TFMessage,
            "OccupancyGrid": OccupancyGrid,
        }
        self.agent = agent
        self.node = rclpy.create_node("emb_bridge")
        self.pub_odom = self.node.create_publisher(Odometry, "/odom", 10)
        self.pub_scan = self.node.create_publisher(LaserScan, "/scan", 10)
        self.pub_js = self.node.create_publisher(JointState, "/joint_states", 10)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.node.create_publisher(OccupancyGrid, "/map", latched)
        self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.node.create_subscription(PoseStamped, "/goal_pose", self._on_goal, 10)
        self.cmd_timeout_s = float(cmd_timeout_s)
        self._last_cmd_t: float | None = None
        self._nav_thread: threading.Thread | None = None
        self.node.create_timer(1.0 / rate_hz, self._tick)
        self._publish_map()

    def _now(self) -> float:
        return float(self.agent.session.clock.now_s())

    def _navigating(self) -> bool:
        return self._nav_thread is not None and self._nav_thread.is_alive()

    def _on_cmd(self, msg: Any) -> None:
        if self._navigating():
            self.node.get_logger().warn("导航执行中，忽略外部 /cmd_vel")
            return
        d = {"linear": {"x": msg.linear.x, "y": msg.linear.y}, "angular": {"z": msg.angular.z}}
        try:
            cmd = cv.twist_to(d, self._now())
        except ValueError as exc:
            self.node.get_logger().warn(f"丢弃非法 /cmd_vel：{exc}")
            return
        self.agent.session.robot.base.send_velocity(cmd)
        self._last_cmd_t = time.monotonic()

    def _on_goal(self, msg: Any) -> None:
        if self._navigating():
            self.node.get_logger().warn("已有导航任务在执行")
            return
        goal = cv.pose_stamped_to(
            {
                "pose": {
                    "position": {"x": msg.pose.position.x, "y": msg.pose.position.y},
                    "orientation": {
                        "x": msg.pose.orientation.x,
                        "y": msg.pose.orientation.y,
                        "z": msg.pose.orientation.z,
                        "w": msg.pose.orientation.w,
                    },
                }
            }
        )

        def run() -> None:
            r = self.agent.navigator.go_to(goal)
            self.node.get_logger().info(f"导航结束：{r.status.name} {r.reason}")

        self._nav_thread = threading.Thread(target=run, name="ros-goal", daemon=True)
        self._nav_thread.start()

    def _publish_map(self) -> None:
        pl = getattr(getattr(self.agent, "navigator", None), "planner", None)
        grid = getattr(pl, "_static", None) or getattr(pl, "base", None)
        if grid is not None:
            self.pub_map.publish(
                _fill(self.M["OccupancyGrid"](), cv.occupancy_from(grid, self._now()))
            )

    def _tick(self) -> None:
        now = self._now()
        robot = self.agent.session.robot
        hb = getattr(self.agent, "heartbeat", None)
        if hb is not None:  # 安全监督的业务心跳：桥接定时器卡住 → 心跳停止 → 监督锁存
            hb.beat()
        if (
            self._last_cmd_t is not None
            and time.monotonic() - self._last_cmd_t > self.cmd_timeout_s
            and not self._navigating()
        ):
            robot.base.stop()
            self._last_cmd_t = None
        if robot.base is not None:
            st = robot.base.read_state()
            self.pub_odom.publish(_fill(self.M["Odometry"](), cv.odometry_from(st)))
            tf = self.M["TFMessage"]()
            p = st.pose
            from emb_core.geometry import Transform

            T = Transform.from_xyz_rpy([p.x_m, p.y_m, 0.0], [0.0, 0.0, p.yaw_rad])
            tf.transforms = [
                _fill(self.M["TransformStamped"](), cv.transform_from(T, "odom", "base_link", now))
            ]
            self.pub_tf.publish(tf)
        scan = getattr(self.agent.navigator, "scan", None)
        if scan is not None:
            try:
                a, r = scan()
                self.pub_scan.publish(_fill(self.M["LaserScan"](), cv.laserscan_from(a, r, now)))
            except ValueError:
                pass
        names, pos = [], []
        for arm_name, arm in robot.arms.items():
            js = arm.read_state()
            names += [f"{arm_name}/{n}" for n in arm.joint_names]
            pos += [float(x) for x in js.position_rad]
        if names:
            self.pub_js.publish(_fill(self.M["JointState"](), cv.joint_state_from(names, pos, now)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ROS 2 桥接节点")
    ap.add_argument("--experiment", default="humanoid_general")
    ap.add_argument("--config-root", default="configs")
    a = ap.parse_args(argv)
    try:
        import rclpy
    except ImportError:
        raise SystemExit("未找到 rclpy：请先安装 ROS 2 并 source setup.bash") from None
    from pathlib import Path

    from emb_apps.assembly import assemble
    from emb_apps.build import build_session
    from emb_core.config import load_experiment, load_nav

    root = Path(a.config_root)
    cfg = load_experiment(a.experiment, config_root=root)
    nav_cfg = load_nav(root, cfg["nav"])
    session = build_session(cfg, root, with_policy=False)
    session.robot.connect()
    asm = assemble(session, cfg, nav_cfg, root, profile="ros")  # 与 serve-robot 同一套装配
    agent = asm.agent
    rclpy.init()
    bridge = BridgeNode(agent)
    bridge.node.get_logger().info("装配清单：\n" + asm.render_manifest())
    try:
        rclpy.spin(bridge.node)
    except KeyboardInterrupt:
        pass
    finally:
        if session.robot.base is not None:
            session.robot.base.stop()
        asm.close()
        bridge.node.destroy_node()
        rclpy.shutdown()
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
