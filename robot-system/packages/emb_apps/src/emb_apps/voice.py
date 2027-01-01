"""语音交互（差距 G12）：唤醒词 → 语音识别 → 指令 / 追问回答 → 语音播报。

引擎可插拔：`SpeechToText.transcribe(audio) -> str`、`TextToSpeech.speak(text)`。
仓库不下载任何模型；真机上可接本地 Whisper / Paraformer（识别）与 Piper / CosyVoice（合成），
只需实现这两个协议。没有引擎时 `TextEngine` 用文本替身（测试 / 控制台模拟）。

流水线（`VoiceAssistant.on_utterance(text)`）：
- 没有唤醒词的句子忽略（防止电视里的话被当成指令）；唤醒后 `listen_s` 内的下一句也接受；
- "停 / 别动 / 急停" 等**安全词**不需要唤醒、直接触发急停（最高优先级）；
- 有待回答的追问时，句子先尝试匹配选项（序号"第二个"、或选项里的关键词）；
- 否则作为新指令提交给服务；
- 机器人的反馈（接受、追问、完成、失败的人话解释）通过 TTS 播报，句式短、先说结论。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from emb_apps.i18n import t as tr

_CN_ORD = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6}
SAFETY_WORDS = ("停下", "停止", "别动", "急停", "stop", "停", "freeze", "halt")


class SpeechToText(Protocol):
    def transcribe(self, audio: Any) -> str: ...


class TextToSpeech(Protocol):
    def speak(self, text: str) -> None: ...


@dataclass
class TextEngine:
    """文本替身：`transcribe` 原样返回，`speak` 记录到列表。"""

    spoken: list[str] = field(default_factory=list)

    def transcribe(self, audio: Any) -> str:
        return str(audio)

    def speak(self, text: str) -> None:
        self.spoken.append(text)


def match_option(text: str, options: Sequence[dict[str, str]]) -> dict[str, str] | None:
    """口语回答 → 追问选项："第二个""2""红色那个""中等的"。"""
    t = text.strip()
    m = re.search(r"第\s*([一二两三四五六\d])\s*个", t) or re.fullmatch(r"\s*(\d)\s*", t)
    if m:
        g = m.group(1)
        i = int(g) if g.isdigit() else _CN_ORD[g]
        return options[i - 1] if 0 < i <= len(options) else None
    best, best_n = None, 0
    for o in options:
        label = o.get("label", "")
        # 与选项文字的最长公共子串（按字）
        n = max(
            (
                k
                for k in range(len(t), 0, -1)
                for i in range(len(t) - k + 1)
                if t[i : i + k] in label
            ),
            default=0,
        )
        if n > best_n:
            best, best_n = o, n
    return best if best_n >= 2 else None


class VoiceAssistant:
    def __init__(
        self,
        submit: Callable[[str], Any],
        answer: Callable[[str], Any],
        estop: Callable[[str], Any],
        tts: TextToSpeech,
        wake_words: Sequence[str] = ("小机", "机器人"),
        listen_s: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
        lang: str = "zh",
    ) -> None:
        self.submit, self.answer, self.estop, self.tts = submit, answer, estop, tts
        self.lang = lang if lang in ("zh", "en") else "zh"  # 播报语言（产品待办 P10）
        self.wake_words = tuple(wake_words)
        self.listen_s = float(listen_s)
        self.clock = clock
        self._awake_until = -1.0
        self.pending_options: list[dict[str, str]] = []

    def on_question(self, question: str, options: Sequence[dict[str, str]]) -> None:
        self.pending_options = list(options)
        sep = "；" if self.lang == "zh" else "; "
        labels = sep.join(
            tr("option", self.lang, i=i, label=o["label"]) for i, o in enumerate(options[:4], 1)
        )
        self.tts.speak(f"{question} {labels}")
        self._awake_until = self.clock() + self.listen_s * 2

    def on_result(
        self, ok: bool, text: str = "", explanation: dict[str, Any] | None = None
    ) -> None:
        if ok:
            self.tts.speak(tr("done_with", self.lang, text=text) if text else tr("done", self.lang))
        else:
            from emb_apps.i18n import localize_explanation

            ex = localize_explanation(explanation or {}, self.lang)
            self.tts.speak(
                tr(
                    "failed",
                    self.lang,
                    title=ex.get("title") or tr("something_wrong", self.lang),
                    advice=ex.get("advice", ""),
                ).strip()
            )

    def on_utterance(self, text: str) -> str:
        """返回处理结果：estop / answered / submitted / ignored / unmatched。"""
        t = text.strip()
        low = t.lower()
        if any(w in low for w in SAFETY_WORDS) and len(t) <= 6:
            self.estop("voice_stop")
            self.tts.speak(tr("stopped", self.lang))
            return "estop"
        woke = next((w for w in self.wake_words if w in t), None)
        now = self.clock()
        if woke:
            t = t.split(woke, 1)[1].lstrip("，,。 ")
            self._awake_until = now + self.listen_s
            if not t:
                self.tts.speak(tr("here", self.lang))
                return "ignored"
        elif now > self._awake_until:
            return "ignored"
        if self.pending_options:
            opt = match_option(t, self.pending_options)
            if opt is not None:
                self.pending_options = []
                self.answer(opt["value"])
                self.tts.speak(tr("ok_option", self.lang, label=opt["label"]))
                return "answered"
        try:
            self.submit(t)
        except Exception as exc:
            self.tts.speak(tr("not_understood", self.lang))
            return f"unmatched: {exc}"
        self.tts.speak(tr("received", self.lang))
        return "submitted"
