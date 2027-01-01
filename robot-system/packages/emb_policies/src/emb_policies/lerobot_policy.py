"""LeRobot 策略适配器（ACT、Diffusion Policy、SmolVLA 等）。

已在 lerobot 0.6.1 上核对（2026-10-29，learning-deploy-plan A6）。lerobot >= 0.4 把归一化从策略里拆到了
处理器流水线（`policy_preprocessor.json` / `policy_postprocessor.json`，与权重放在同一目录）：
观测先过 preprocessor（加 batch 维、搬设备、归一化），动作再过 postprocessor（反归一化、搬回 CPU）。
目录里没有处理器文件（旧版本导出的权重）时退回直接调用策略。

特征映射（ADR-0010）：
- 本项目 `Observation` → LeRobot 的 batch 字典：
  - `observation.state`：`state_keys` 中各机械臂的关节位置拼接（单位按 `degrees` 换算）；
  - `observation.images.<相机>`：`image_keys` 中各相机图像，(1, 3, H, W) float32，范围 [0, 1]；
  - `task`：可选语言指令（SmolVLA 等语言条件策略）。
- LeRobot 输出 → `ActionChunk`：`select_action` 每次返回一步动作；需要整块时用 `predict_action_chunk`（如可用）。
- torch / lerobot 只在本模块导入（tools/layers.yaml）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import PolicySpec
from emb_core.registry import BuildContext
from emb_core.types import ActionChunk, Observation

try:
    import torch
except ImportError as exc:
    raise ImportError("需要安装 LeRobot 依赖：uv sync --extra lerobot") from exc


class LeRobotPolicy:
    """加载 LeRobot 预训练 / 微调后的策略。"""

    def __init__(
        self,
        pretrained_path: str,
        action_names: Sequence[str],
        policy_class: str = "act",
        state_keys: Sequence[str] = ("main",),
        image_keys: Sequence[str] = (),
        task: str = "",
        degrees: bool = True,
        device: str = "cpu",
        horizon: int = 1,
        dt_s: float = 1.0 / 30.0,
    ) -> None:
        self._device = torch.device(device)
        self._policy = self._load(policy_class, pretrained_path)
        self._pre, self._post = self._load_processors(pretrained_path, device)
        self._state_keys = tuple(state_keys)
        self._image_keys = tuple(image_keys)
        self._task = task
        self._degrees = bool(degrees)
        self._spec = PolicySpec(
            action_names=tuple(action_names),
            image_keys=self._image_keys,
            horizon=int(horizon),
            dt_s=float(dt_s),
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> LeRobotPolicy:
        params = dict(cfg)
        params.setdefault("action_names", ctx.extras.get("action_names"))
        if not params.get("action_names"):
            raise ConfigError("LeRobotPolicy 需要 action_names")
        return cls(**params)

    def _load(self, policy_class: str, path: str) -> Any:
        try:
            if policy_class == "act":
                from lerobot.policies.act.modeling_act import ACTPolicy as Cls
            elif policy_class == "diffusion":
                from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as Cls
            elif policy_class == "smolvla":
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Cls
            else:
                raise ConfigError(f"不支持的 LeRobot 策略类型：{policy_class}")
        except ImportError as exc:
            raise ConfigError(f"LeRobot 策略模块导入失败，请核对 LeRobot 版本：{exc}") from exc
        policy = Cls.from_pretrained(path)
        policy.to(self._device)
        policy.eval()
        return policy

    def _load_processors(self, path: str, device: str) -> tuple[Any, Any]:
        from pathlib import Path

        if not (Path(path) / "policy_preprocessor.json").is_file():
            return None, None
        from lerobot.policies.factory import make_pre_post_processors

        pre, post = make_pre_post_processors(
            self._policy.config,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        return pre, post

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        self._policy.reset()

    def _batch(self, obs: Observation) -> dict[str, Any]:
        state = np.concatenate([np.asarray(obs.joint(k).position_rad) for k in self._state_keys])
        if self._degrees:
            state = np.rad2deg(state)
        batch: dict[str, Any] = {
            "observation.state": torch.as_tensor(
                state, dtype=torch.float32, device=self._device
            ).unsqueeze(0)
        }
        for key in self._image_keys:
            if key not in obs.images:
                raise ValidationError(f"观测缺少相机 {key!r}")
            img = torch.as_tensor(
                np.array(obs.images[key].color), device=self._device
            )  # 拷贝：观测数组只读
            batch[f"observation.images.{key}"] = img.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if self._task:
            batch["task"] = [self._task]
        return batch

    def act(self, obs: Observation) -> ActionChunk:
        """horizon == 1：`select_action`（LeRobot 内部维护动作队列）；horizon > 1：`predict_action_chunk`。"""
        n = len(self._spec.action_names)
        with torch.inference_mode():
            batch = self._batch(obs)
            if self._pre is not None:
                batch = self._pre(batch)
            if self._spec.horizon == 1:
                action = self._policy.select_action(batch)
            else:
                predict = getattr(self._policy, "predict_action_chunk", None)
                if not callable(predict):
                    raise ConfigError(
                        f"{type(self._policy).__name__} 没有 predict_action_chunk，horizon 只能为 1"
                    )
                action = predict(batch)
            if self._post is not None:
                action = self._post(action)
        arr = action.detach().to("cpu").numpy().astype(np.float64).reshape(-1, n)
        if arr.shape[0] < self._spec.horizon:
            raise ValidationError(
                f"策略只输出了 {arr.shape[0]} 步，配置 horizon={self._spec.horizon}"
            )
        if self._degrees:
            arr = np.deg2rad(arr)
        return ActionChunk(
            obs.stamp_s, self._spec.dt_s, arr[: self._spec.horizon], self._spec.action_names
        )
