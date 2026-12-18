"""OpenAI-compatible HTTP 裁判客户端（stdlib ``urllib``，无第三方依赖）。

- 默认 provider: DeepSeek（``https://api.deepseek.com/v1`` / ``deepseek-chat``）
- 支持多 provider：配置里列出多个，``JudgePool`` 逐个调用并汇总
- **API key 只从环境变量读**，不打印、不落盘、不进报告
- 429/5xx 退避重试；错误信息不含 key
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_CONFIG = {
    "providers": [
        {
            "name": "deepseek",
            "type": "openai_compatible",
            "base_url": "https://api.deepseek.com/v1",
            "chat_path": "/chat/completions",
            "model": "deepseek-chat",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.0,
            "max_tokens": 512,
            "timeout_s": 60,
            "max_retries": 2,
        }
    ]
}


class JudgeConfigError(Exception):
    """配置错误（字段缺失、类型不对）。"""


class JudgeUnavailable(Exception):
    """无法调用裁判（缺 API key / 网络不可达 / 重试耗尽）。"""


@dataclass
class JudgeUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, other: "JudgeUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens


@dataclass
class ChatResult:
    text: str
    usage: dict = field(default_factory=dict)
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    raw: dict = field(default_factory=dict)
    cached: bool = False


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_judge_config(path: str | None = None) -> dict:
    """读取裁判配置。``path=None`` → 只用内置默认（DeepSeek）。

    支持 YAML；没有 PyYAML 时抛 ``JudgeConfigError``（明确说明）。
    """
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))   # deep copy
    if path:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise JudgeConfigError(f"读取 YAML 配置需要 PyYAML: {e}") from e
        try:
            with open(path, "r", encoding="utf-8") as f:
                over = yaml.safe_load(f) or {}
        except FileNotFoundError as e:
            raise JudgeConfigError(f"配置文件不存在: {path}") from e
        except Exception as e:  # noqa: BLE001
            raise JudgeConfigError(f"配置解析失败: {e}") from e
        if not isinstance(over, dict):
            raise JudgeConfigError("配置文件顶层必须是对象")
        cfg = _deep_merge(cfg, over)
    providers = cfg.get("providers")
    if not isinstance(providers, list) or not providers:
        raise JudgeConfigError("配置必须包含非空的 providers 列表")
    for p in providers:
        for key in ("name", "base_url", "model", "api_key_env"):
            if not isinstance(p.get(key), str) or not p[key]:
                raise JudgeConfigError(f"provider 缺字段: {key}")
    return cfg


class OpenAICompatibleClient:
    """OpenAI ``/chat/completions`` 风格的最小客户端（stdlib urllib）。"""

    def __init__(self, provider_cfg: dict, *, sleep=time.sleep):
        self.cfg = dict(provider_cfg)
        self.name = self.cfg["name"]
        self.model = self.cfg["model"]
        self.timeout_s = float(self.cfg.get("timeout_s", 60))
        self.max_retries = int(self.cfg.get("max_retries", 2))
        self._sleep = sleep

    # ── key ──
    def api_key(self) -> str:
        key = os.environ.get(self.cfg["api_key_env"], "").strip()
        if not key:
            raise JudgeUnavailable(
                f"缺少 API key 环境变量 {self.cfg['api_key_env']}")
        return key

    def available(self) -> bool:
        try:
            self.api_key()
            return True
        except JudgeUnavailable:
            return False

    # ── 请求 ──
    def chat(self, messages: list[dict]) -> ChatResult:
        key = self.api_key()
        url = self.cfg["base_url"].rstrip("/") + self.cfg.get(
            "chat_path", "/chat/completions")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "max_tokens": int(self.cfg.get("max_tokens", 512)),
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    url, data=data, method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {key}",
                    })
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency = (time.time() - t0) * 1000.0
                choices = raw.get("choices") or []
                text = ""
                if choices:
                    text = (choices[0].get("message") or {}).get("content") or ""
                return ChatResult(
                    text=text,
                    usage=raw.get("usage") or {},
                    provider=self.name,
                    model=self.model,
                    latency_ms=round(latency, 1),
                    raw=raw,
                )
            except urllib.error.HTTPError as e:
                last_err = e
                # 4xx（除 429）不重试
                if e.code not in (429, 500, 502, 503, 504):
                    detail = ""
                    try:
                        detail = e.read().decode("utf-8", "replace")[:300]
                    except Exception:  # noqa: BLE001
                        pass
                    raise JudgeUnavailable(
                        f"HTTP {e.code} from {self.name}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = e
            if attempt < self.max_retries:
                self._sleep(0.5 * (2 ** attempt))
        raise JudgeUnavailable(
            f"重试耗尽（{self.name}）: {type(last_err).__name__}: {last_err}")


class JudgePool:
    """多 provider 的裁判池。"""

    def __init__(self, config: dict, *, client_factory=None):
        providers = config.get("providers") or []
        if not providers:
            raise JudgeConfigError("providers 为空")
        factory = client_factory or OpenAICompatibleClient
        self.clients = [factory(p) for p in providers]
        self.usage = JudgeUsage()

    def available_clients(self) -> list:
        return [c for c in self.clients if c.available()]

    def any_available(self) -> bool:
        return bool(self.available_clients())

    def judge(self, messages: list[dict], *, cache=None) -> list[ChatResult]:
        """对每个可用 provider 调一次；返回结果列表。"""
        results: list[ChatResult] = []
        for client in self.available_clients():
            if cache is not None:
                hit = cache.get(client.name, client.model,
                                client.cfg.get("temperature", 0.0), messages)
                if hit is not None:
                    r = ChatResult(text=hit, provider=client.name,
                                   model=client.model, cached=True)
                    results.append(r)
                    continue
            r = client.chat(messages)
            if cache is not None:
                cache.put(client.name, client.model,
                          client.cfg.get("temperature", 0.0), messages,
                          r.text)
            for k in ("prompt_tokens", "completion_tokens"):
                if k in r.usage:
                    setattr(self.usage, k, getattr(self.usage, k)
                            + int(r.usage.get(k, 0)))
            results.append(r)
        if not results:
            raise JudgeUnavailable("没有可用的裁判 provider（缺 API key）")
        return results
