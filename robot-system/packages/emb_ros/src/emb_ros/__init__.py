"""ROS 2 桥接（平台缺口 G3）。

- `emb_ros.convert`：本项目类型 ↔ ROS 消息字段（字典形式，不依赖 rclpy，可离线测试）；
- `emb_ros.node`：rclpy 节点（`/cmd_vel`、`/odom`、`/scan`、`/joint_states`、`/tf`、`/navigate_to`），
  只在系统安装了 ROS 2 时可用。
"""
