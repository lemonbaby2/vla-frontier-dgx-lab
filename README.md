# 前沿 VLA / 世界模型 · DGX 实跑实验室

> 2026-12-05 · 把语雀《CZ具身智能基础班》课件实验 + 前沿 VLA/WM 模型，在 NVIDIA DGX Spark (GB10) 上做可复核的验证，产物全部回传本仓库。

## 30 秒结论

| 项 | 状态 |
|---|---|
| 模型真实性核实 | ✅ 20+ 模型逐个查证，12 个有官方开源仓库、6 个未找到（已标注） |
| DGX 实跑 | ✅ **SmolVLA 前向 PASS** + **π0 官方 4 项测试 PASS** |
| 设备探测 | ✅ 三台 GB10 实测，2 台可用、1 台只读 |
| 全量训练 20+ 模型 | ❌ 物理不可行（GB10 非 H100，3B~10B 模型无法全量预训练） |

## 目录

```
docs/
  VLA_WM_模型矩阵_核实与可跑性.md   # 20+ 模型逐个核实 + 可跑性分级
device_probe/
  DGX_三机实测_20261205.md          # GPU/进程/环境/网络实测
experiments/
  scripts/smolvla_pretrained_forward.py   # 可复现实验脚本
  results/smolvla_forward_gb10.json       # SmolVLA 前向结果
  results/smolvla_run.log
  results/pi0_official_tests.log          # π0 4 项测试 PASS 日志
```

## 复现

### SmolVLA（spark-1fa0）

```bash
HF_ENDPOINT=https://hf-mirror.com \
/home/nvidia/miniconda3/envs/lerobot/bin/python -u experiments/scripts/smolvla_pretrained_forward.py
```

预期：动作块 `(1, 50, 6)`，finite=True，前向 ~0.7s。

### π0（spark-1fa0）

```bash
cd /home/nvidia/openpi && HF_ENDPOINT=https://hf-mirror.com \
/home/nvidia/miniconda3/envs/openpi/bin/python -m pytest src/openpi/models/pi0_test.py -v
```

预期：4 passed in ~5.85s。

## 关键事实

- **三台 DGX 全是 GB10（128GB 统一内存）**，不是 H100/A100。定位是推理与轻量微调。
- `huggingface.co` 直连不通，必须 `HF_ENDPOINT=https://hf-mirror.com`。
- spark-d69d GPU 96% 被 `krig-miner` 占用，按边界未终止。
- spark-a8d2 是旧生产机，全程只读。

## 相关仓库（同一账号）

- `lemonbaby2/vla-wm-vlm-course-pack` — VLA/WM/VLM 六套课程 + 4 个 Windows 实验
- `lemonbaby2/learn-world-model`、`lerobot`、`smol-course`、`vla-pazhou`
- 语雀培训包（桌面）：`CZ具身智能周末培训包_20261203_完整版.zip`（816MB）

🦾 小钛
