"""
LLM 客户端 —— 支持 OpenAI 及任何兼容 API（Ollama、本地模型等）。
通过环境变量或 .env 文件配置；未配置时优雅降级（仅关闭 LLM 功能）。
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_dotenv() -> None:
    """内置极简 .env 加载，避免引入 python-dotenv 依赖。"""
    root = Path(__file__).parent.parent.parent
    for candidate in (root / ".env", root / ".env.local"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key not in os.environ:
                    os.environ[key] = val


_load_dotenv()


class LLMClient:
    """
    OpenAI 兼容 LLM 客户端。

    配置优先级：构造参数 > 环境变量（OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL）。
    当 api_key 为空时，is_available() 返回 False，ask/ask_json 将抛出 RuntimeError。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key: str = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url: str = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "")
            or "https://api.openai.com/v1"
        )
        self.model: str = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self._openai: Any = None

    # ── 懒加载 openai ─────────────────────────────────────────────────────────

    def _get_openai(self) -> Any:
        if self._openai is not None:
            return self._openai
        try:
            import openai as _openai_mod
        except ImportError:
            print("[LLM] openai 未安装，自动执行 pip install openai...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "openai"],
                check=True,
            )
            importlib.invalidate_caches()
            import openai as _openai_mod  # type: ignore[no-redef]

        self._openai = _openai_mod.OpenAI(
            api_key=self.api_key or "sk-no-key",
            base_url=self.base_url,
        )
        return self._openai

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """API key 已设置时返回 True。"""
        return bool(self.api_key and self.api_key != "sk-no-key")

    def ask(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """发送 prompt，返回纯文本回复。"""
        if not self.is_available():
            raise RuntimeError(
                "LLM 不可用：请在 .env 或环境变量中设置 OPENAI_API_KEY"
            )
        client = self._get_openai()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    def ask_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """
        发送 prompt，解析并返回 JSON 字典。
        先尝试 response_format=json_object；若模型不支持则 fallback 到文本解析。
        """
        if not self.is_available():
            raise RuntimeError(
                "LLM 不可用：请在 .env 或环境变量中设置 OPENAI_API_KEY"
            )
        client = self._get_openai()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {"role": "user", "content": prompt + "\n\n请只返回合法 JSON，不要添加 Markdown 代码块。"}
        )

        text = ""
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            text = (resp.choices[0].message.content or "").strip()
        except Exception:
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
            text = (resp.choices[0].message.content or "").strip()

        # 去掉 ```json ... ``` 包裹
        if text.startswith("```"):
            lines = text.splitlines()
            inner = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(inner).strip()

        return json.loads(text)


# ── 全局单例 ──────────────────────────────────────────────────────────────────

_default_client: LLMClient | None = None


def get_client() -> LLMClient:
    """返回进程级单例 LLMClient（首次调用时按环境变量初始化）。"""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


def reset_client() -> None:
    """测试时重置单例。"""
    global _default_client
    _default_client = None
