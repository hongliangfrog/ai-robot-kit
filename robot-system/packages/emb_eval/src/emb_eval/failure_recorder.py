"""失败试验录制：每次试验都录制，只保存失败的那些（方案 8.0.9"任何一次失败都能复现"）。

用法（`emb eval --record-failures`）::

    fr = FailureRecorder(out / "failures", experiment, action_arms, fps)
    runner.run(record_factory=fr.recorder_for, on_trial=fr.finish)

保存格式与采集数据相同（ADR-0011），可以直接用 `emb replay` 回放、用 `emb data-check` 检查。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from emb_core.log import get_logger
from emb_core.types import JointCommand, Observation
from emb_data.episode import EpisodeRecorder
from emb_data.schema import EpisodeMeta
from emb_eval.protocol import Trial
from emb_eval.runner import TrialResult

_log = get_logger(__name__)


class FailureRecorder:
    def __init__(
        self,
        out_dir: str | Path,
        experiment: str,
        action_arms: Sequence[str],
        fps: float,
        max_saved: int = 200,
        save_successes: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.experiment = experiment
        self.action_arms = tuple(action_arms)
        self.fps = float(fps)
        self.max_saved = int(max_saved)
        self.save_successes = bool(save_successes)
        self.saved = 0
        self._current: EpisodeRecorder | None = None
        self._trial: Trial | None = None

    def recorder_for(
        self, trial: Trial
    ) -> Callable[[Observation, Mapping[str, JointCommand]], None]:
        self._current = EpisodeRecorder(self.action_arms)
        self._trial = trial
        return self._current.record

    def finish(self, result: TrialResult) -> None:
        rec, trial = self._current, self._trial
        self._current, self._trial = None, None
        if rec is None or trial is None or rec.num_frames < 2:
            return
        if result.success and not self.save_successes:
            return
        if self.saved >= self.max_saved:
            return
        meta = EpisodeMeta(
            episode_id=f"trial_{result.index:04d}_{result.condition}"[:128],
            task=f"eval:{self.experiment}",
            robot=self.experiment,
            fps=self.fps,
            num_frames=rec.num_frames,
            success=result.success,
            object_id=str(trial.condition.params.get("object_id", "")),
            position_id=trial.condition.name,
            lighting="sim",
            operator="eval",
            notes=f"status={result.status} reason={result.reason} seed={result.seed}",
            tags=("eval", "failure" if not result.success else "success"),
        )
        try:
            rec.save(self.out_dir, meta)
            self.saved += 1
        except Exception:  # 录制失败不能中断评测
            _log.exception("保存失败录像出错", extra={"fields": {"trial": result.index}})
