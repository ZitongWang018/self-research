from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class AdaptationState:
    """跨轮次保留的简单状态（可手工改 JSON 重置）。轮次以外层 loop 为准。"""

    best_metrics: dict[str, float] = field(default_factory=dict)
    last_metrics: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def update_from_metrics(self, m: Mapping[str, float]) -> None:
        self.last_metrics = dict(m)
        for k, v in m.items():
            prev = self.best_metrics.get(k)
            if prev is None or v > prev:
                self.best_metrics[k] = v
        self.history.append(dict(m))
        # 只保留最近 20 轮历史
        if len(self.history) > 20:
            self.history = self.history[-20:]

    @classmethod
    def load(cls, path: Path) -> "AdaptationState":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            best_metrics={str(k): float(v) for k, v in (raw.get("best_metrics") or {}).items()},
            last_metrics={str(k): float(v) for k, v in (raw.get("last_metrics") or {}).items()},
            history=list(raw.get("history") or []),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "best_metrics": self.best_metrics,
                    "last_metrics": self.last_metrics,
                    "history": self.history,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def _suggest_params_llm(
    bounds: Mapping[str, Any],
    state: AdaptationState,
) -> dict[str, Any] | None:
    """
    用 LLM 根据历史指标智能建议下一组参数。
    返回 None 表示 LLM 不可用或失败（调用方应回退到随机策略）。
    """
    from ..llm.client import get_client

    client = get_client()
    if not client.is_available():
        return None

    # 历史太少时 LLM 没有足够信息，不值得调用
    if len(state.history) < 2:
        return None

    try:
        prompt = f"""你是超参数优化专家。根据以下历史实验结果，建议下一组最有潜力的参数。

## 参数空间（bounds）
```json
{json.dumps(dict(bounds), ensure_ascii=False, indent=2)}
```

## 历史指标记录（最近 {len(state.history)} 轮）
```json
{json.dumps(state.history, ensure_ascii=False, indent=2)}
```

## 最优指标
```json
{json.dumps(state.best_metrics, ensure_ascii=False, indent=2)}
```

请给出下一组最有潜力的参数，仅返回 JSON（参数名: 参数值）：
"""
        result = client.ask_json(prompt)
        # 验证并裁剪到 bounds 范围
        params: dict[str, Any] = {}
        for key, spec in bounds.items():
            if key not in result:
                return None  # 缺少参数，放弃 LLM 结果
            val = result[key]
            if isinstance(spec, list) and len(spec) == 2 and all(isinstance(x, (int, float)) for x in spec):
                lo, hi = float(spec[0]), float(spec[1])
                val = max(lo, min(hi, float(val)))
            elif isinstance(spec, list) and spec:
                if val not in spec:
                    val = spec[0]
            params[key] = val
        print(f"[adapt] 🧠 LLM 建议参数: {params}", flush=True)
        return params
    except Exception as e:
        print(f"[adapt] ⚠️ LLM 参数建议失败 ({e})，回退随机策略。", flush=True)
        return None


def suggest_next_params(
    bounds: Mapping[str, Any],
    mode: str,
    state: AdaptationState,
    seed: int,
) -> dict[str, Any]:
    """
    根据 bounds 生成下一组参数。
    策略优先级：llm（有足够历史）> perturb > random

    bounds 示例：
      lr: [1e-5, 1e-2]
      batch_size: [16, 32, 64]
    mode: random | perturb | llm（有 LLM 时自动升级）
    """
    # 尝试 LLM 建议（mode=llm 或有足够历史时）
    if mode == "llm" or (mode == "perturb" and len(state.history) >= 3):
        llm_params = _suggest_params_llm(bounds, state)
        if llm_params is not None:
            return llm_params

    # 回退：随机 / perturb
    rng = random.Random(seed)
    out: dict[str, Any] = {}
    for key, spec in bounds.items():
        if isinstance(spec, list) and len(spec) == 2 and all(isinstance(x, (int, float)) for x in spec):
            lo, hi = float(spec[0]), float(spec[1])
            if mode == "perturb" and key in state.last_metrics:
                mid = state.last_metrics.get(key, (lo + hi) / 2)
                span = (hi - lo) * 0.1
                out[key] = max(lo, min(hi, mid + rng.uniform(-span, span)))
            else:
                out[key] = lo + (hi - lo) * rng.random()
        elif isinstance(spec, list) and spec:
            out[key] = rng.choice(spec)
        else:
            out[key] = spec
    return out
