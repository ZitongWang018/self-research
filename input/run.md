---
campaign_id: "example-campaign"
family: "default"
notes: "替换为你的课题说明"

auto_run: false
auto_evolve_rules: false

generated_signals_path: input/signals.generated.yaml

stop:
  max_rounds: 5
  max_seconds: 3600
  allow_infinite: false
  require_all_goals: false
  goals: []

param_space:
  mode: grid
  bounds: {}

experiment:
  command: []
  env: {}

hypotheses: []

evolve_rules: []
---

## Observe

（现象、文献、已有数据；如实写，不编造数值。）

## Plan

（本轮要验证什么、对照组、记录路径、预计指标写入 `metrics.json` 的字段名。）
