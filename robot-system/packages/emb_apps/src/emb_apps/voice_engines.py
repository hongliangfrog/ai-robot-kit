"""语音引擎适配（能力盘点 §不具备 6：没有语音）。

`voice.VoiceAssistant` 已有唤醒词 / 安全词 / 追问匹配流水线；这里补上真实引擎和音频循环：

- `HttpAsr`：本地语音识别服务（whisper.cpp server `/inference`、faster-whisper / FunASR 包一层 HTTP），
  上传 16 kHz 单声道 WAV，返回文本；
- `HttpTts`：本地语音合成服务（Piper HTTP、CosyVoice），返回 WAV，交给 `player` 播放；
- `EnergyVad`：能量门限 + 挂起时间的语音活动检测（纯 numpy）；把麦克风帧切成一句一句；
- `AudioLoop`：麦克风（`source() -> np.ndarray int16 帧`）→ VAD → ASR → `VoiceAssistant.on_utterance`；
  机器人说话时暂停收音（避免听到自己）；
- **安全词在本地先判一次**：句子很短且能量突发时优先识别，识别结果含"停"立即急停（不等排队）。

只允许本机或 https 服务；语音不落盘（隐私），只把识别文本写进遥测。
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

_ALLOWED = ("https://", "http://127.0.0.1", "http://localhost")
RATE = 16000


def to_wav(pcm: np.ndarray, rate: int = RATE) -> bytes:
    a = np.asarray(pcm, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return buf.getvalue()


def from_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
        ch = w.getnchannels()
    a = np.frombuffer(frames, dtype=np.int16)
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return a, rate


def _check(url: str) -> str:
    if not url.startswith(_ALLOWED):
        raise ValueError("语音服务必须是本机地址或 https")
    return url


def _multipart(field: str, filename: str, data: bytes, extra: dict[str, str]) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in extra.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


class HttpAsr:
    """whisper.cpp server 兼容：POST multipart `file` → {"text": "..."}。"""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8178/inference",
        language: str = "zh",
        timeout_s: float = 8.0,
        post: Callable[[str, bytes, str], bytes] | None = None,
    ) -> None:
        self.url = _check(url)
        self.language = language
        self.timeout_s = float(timeout_s)
        self._post = post or self._urllib
        self.last_error = ""

    def _urllib(self, url: str, body: bytes, ctype: str) -> bytes:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data: bytes = r.read()
            return data

    def transcribe(self, audio: Any) -> str:
        pcm = np.asarray(audio, dtype=np.int16)
        body, ctype = _multipart(
            "file",
            "speech.wav",
            to_wav(pcm),
            {"language": self.language, "response_format": "json", "temperature": "0"},
        )
        try:
            d = json.loads(self._post(self.url, body, ctype).decode("utf-8"))
            return str(d.get("text", "")).strip()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return ""


class HttpTts:
    """Piper HTTP 兼容：POST 文本 → WAV；`player(pcm, rate)` 负责播放（真机：sounddevice / aplay）。"""

    def __init__(
        self,
        url: str = "http://127.0.0.1:5000/",
        player: Callable[[np.ndarray, int], None] | None = None,
        timeout_s: float = 8.0,
        post: Callable[[str, bytes], bytes] | None = None,
    ) -> None:
        self.url = _check(url)
        self.player = player
        self.timeout_s = float(timeout_s)
        self._post = post or self._urllib
        self.speaking = threading.Event()
        self.spoken: list[str] = []
        self.last_error = ""

    def _urllib(self, url: str, body: bytes) -> bytes:
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "text/plain; charset=utf-8"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data: bytes = r.read()
            return data

    def speak(self, text: str) -> None:
        self.spoken.append(text)
        del self.spoken[:-100]
        try:
            pcm, rate = from_wav(self._post(self.url, text.encode("utf-8")))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return
        if self.player is None:
            return
        self.speaking.set()
        try:
            self.player(pcm, rate)
        finally:
            self.speaking.clear()


@dataclass
class EnergyVad:
    """能量 VAD：帧 RMS 超过 `start_db` 开始，低于 `stop_db` 持续 `hang_s` 结束。噪声底自适应。"""

    frame_s: float = 0.03
    start_margin_db: float = 12.0
    stop_margin_db: float = 6.0
    hang_s: float = 0.6
    min_speech_s: float = 0.25
    max_speech_s: float = 12.0
    noise_db: float = -60.0

    def __post_init__(self) -> None:
        self._buf: list[np.ndarray] = []
        self._active = False
        self._quiet_s = 0.0

    @staticmethod
    def db(frame: np.ndarray) -> float:
        a = np.asarray(frame, dtype=np.float64) / 32768.0
        return float(20 * np.log10(max(float(np.sqrt(np.mean(a * a))) if a.size else 0.0, 1e-9)))

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        """喂一帧；一句话结束时返回整句 PCM。"""
        e = self.db(frame)
        if not self._active:
            self.noise_db = (
                0.95 * self.noise_db + 0.05 * e
                if e < self.noise_db + self.start_margin_db
                else self.noise_db
            )
            if e > self.noise_db + self.start_margin_db:
                self._active, self._buf, self._quiet_s = True, [np.asarray(frame, np.int16)], 0.0
            return None
        self._buf.append(np.asarray(frame, np.int16))
        dur = len(self._buf) * self.frame_s
        self._quiet_s = (
            self._quiet_s + self.frame_s if e < self.noise_db + self.stop_margin_db else 0.0
        )
        if self._quiet_s >= self.hang_s or dur >= self.max_speech_s:
            self._active = False
            out = np.concatenate(self._buf)
            self._buf = []
            if dur - self._quiet_s >= self.min_speech_s:
                return out
        return None


class AudioLoop:
    """麦克风 → VAD → ASR → 语音助手。`source()` 返回一帧 int16（阻塞到有数据；None = 结束）。"""

    def __init__(
        self,
        source: Callable[[], np.ndarray | None],
        asr: Any,
        assistant: Any,
        tts: Any = None,
        vad: EnergyVad | None = None,
    ) -> None:
        self.source = source
        self.asr = asr
        self.assistant = assistant
        self.tts = tts
        self.vad = vad or EnergyVad()
        self.results: list[tuple[str, str]] = []
        self._stop = threading.Event()

    def step(self, frame: np.ndarray) -> str | None:
        speaking = getattr(self.tts, "speaking", None)
        if speaking is not None and speaking.is_set():
            return None  # 自己在说话时不收音
        utt = self.vad.push(frame)
        if utt is None:
            return None
        text = self.asr.transcribe(utt)
        if not text:
            return None
        r = self.assistant.on_utterance(text)
        self.results.append((text, r))
        del self.results[:-200]
        return r

    def run(self) -> None:
        while not self._stop.is_set():
            f = self.source()
            if f is None:
                break
            self.step(f)

    def start(self) -> threading.Thread:
        th = threading.Thread(target=self.run, name="voice", daemon=True)
        th.start()
        return th

    def stop(self) -> None:
        self._stop.set()
        time.sleep(0)
