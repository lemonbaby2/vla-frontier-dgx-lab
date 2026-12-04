# 前沿 VLA / WM 模型矩阵：真实性核实与 DGX 可跑性评估

> 核实日期：2026-12-05 · 方法：GitHub 仓库搜索 + NVIDIA GB10 实跑
> 原则：**只写查证过的**。没开源 / 没找到官方仓库的，明确标注，不猜测。

## 一、结论先行

| 判定 | 数量 | 说明 |
|---|---:|---|
| ✅ 真实开源，有官方 GitHub 仓库 | 12 | 可直接 clone 部署/微调 |
| 🟡 有仓库但非官方 / 星数极低 / 版本存疑 | 5 | 需人工确认来源 |
| ❌ 未找到官方开源仓库 | 6 | 闭源或未公开，无法训练 |
| ✅ 已在 DGX GB10 实跑通过 | 2 | SmolVLA 前向 + π0 官方 4 项测试 |

**硬约束先说清楚**：三台 DGX 都是 **NVIDIA GB10（128GB 统一内存）**，不是 H100/A100。
能做的是**推理、前向验证、LoRA 级轻量微调**；**3B~10B 模型的全量预训练不现实**。
"20+ 模型全部训练"在这个硬件上物理不可行——本仓库给的是**可复核的分级落地**。

---

## 二、机器人领域 VLA 模型核实

| 用户列表 | 官方/权威仓库 | Stars | 开源状态 | GB10 可跑性 | 判定 |
|---|---|---:|---|---|---|
| 蚂蚁灵波 LingBot-VLA 1.0 | `Robbyant/lingbot-vla` | 1906 | ✅ 开源 | LoRA 微调可行 | ✅ |
| 蚂蚁灵波 LingBot-VLA 2.0 | `Robbyant/lingbot-vla-v2` | 1151 | ✅ 开源 | LoRA 微调可行 | ✅ |
| 英伟达 GR00T N1.x | `NVIDIA/Isaac-GR00T` | 8443 | ✅ Apache 2.0 | 推理可行；DGX 已有 N1.6 权重 | ✅ |
| Physical Intelligence π0/π0.5 | `Physical-Intelligence/openpi` | — | ✅ 开源 | **已实跑 4 测试 PASS** | ✅ |
| π0.6 | `hzm8341/pi0.6`（第三方） | 144 | 🟡 非官方 | 待核 | 🟡 |
| π0.7 | 未找到 | — | ❌ | 不可得 | ❌ |
| SmolVLA | HuggingFace `lerobot/smolvla_base`（论文 arXiv:2506.01844） | — | ✅ 开源 | **已实跑前向 PASS** | ✅ |
| 宇树 UniFoLM-VLA-0 | `unitreerobotics/unifolm-vla` | 658 | ✅ 开源 | 推理可行 | ✅ |
| 宇树 UniFoLM 世界模型 | `unitreerobotics/unifolm-world-model-action` | 1171 | ✅ 开源 | WM+动作联合 | ✅ |
| 小米 Xiaomi-Robotics-0 | `XiaomiRobotics/Xiaomi-Robotics-0` | 665 | ✅ 开源 | 消费级显卡推理 | ✅ |
| 小米 Xiaomi-Robotics-1 | `XiaomiRobotics/Xiaomi-Robotics-1` | 774 | ✅ 开源 | 同上 | ✅ |
| 逐际动力 FluxVLA | `FluxVLA/FluxVLA` | 806 | ✅ 开源 | 工程底座 | ✅ |
| 智平方 AlphaBrain | `AlphaBrainGroup/AlphaBrain` | 256 | ✅ 开源 | 工具链 | ✅ |
| 北京人形 RoboMIND | `x-humanoid-robomind/x-humanoid-robomind.github.io` | 144 | ✅ 数据集 | 数据集非模型 | ✅ |
| 千寻 Spirit v1.5 | 未找到官方仓库 | — | ❌ | 不可得 | ❌ |
| 北京人形 XR-1 | 未找到官方仓库 | — | ❌ | 不可得 | ❌ |
| 优必选 Thinker | 未找到官方仓库 | — | ❌ | 不可得 | ❌ |
| 星海图 G0/G0.5 | 仅第三方 `csgaole/GalaxeaVLA-G0.5`（0★） | 🟡 | 🟡 | 不可确认 | 🟡 |
| 乐聚 KUAVO-VLA-1.0 | 仅第三方 `wenke-huang/kuavo-pi05-vla`（0★） | 🟡 | 🟡 | 基于 LingBot-VLA 2 二训 | 🟡 |

---

## 三、自动驾驶 VLA 模型核实

| 用户列表 | 官方/权威仓库 | Stars | 开源状态 | 判定 |
|---|---|---:|---|---|
| 英伟达 Alpamayo-R1 | `NVlabs/alpamayo` | 2083 | ✅ 开源 | ✅ |
| Alpamayo 1.5 / 2 | `NVlabs/alpamayo1.5` / `alpamayo2` | 378 / 324 | ✅ 开源 | ✅ |
| 小米 UniDriveVLA | `xiaomi-research/unidrivevla` | 264 | ✅ 开源 | ✅ |
| DriveVLM（清华 MARS） | `Tsinghua-MARS-Lab/DriveVLM` | 97 | ✅ 开源 | ✅ |
| 理想 DriveVLM-RL | 仅 `zilin-huang/DriveVLM-RL`（2★，非官方） | 🟡 | 🟡 | 🟡 |
| 阿里 Qwen-Drive-1.0-4B | 未找到官方仓库 | — | ❌ | ❌ |

---

## 四、世界模型（WM）

| 资源 | 仓库 | 状态 |
|---|---|---|
| Learn World Models（Datawhale） | 你已有 `lemonbaby2/learn-world-model` | ✅ 已克隆 |
| VAE 编码器训练实验 | 你已有 `vla-wm-vlm-course-pack/outputs/wm_vae` | ✅ 已跑（损失 0.1287→0.0122，在 Windows RTX） |
| UniFoLM World Model Action | `unitreerobotics/unifolm-world-model-action` ★1171 | ✅ 开源待部署 |

---

## 五、DGX 设备实测（只读）

| 设备 | GPU | 显存占用 | 磁盘 | 可用环境 | 结论 |
|---|---|---|---|---|---|
| spark-1fa0 (100.71.45.84) | GB10 | sglang 44.5G + 其他 ~2G | 95%（剩 182G） | lerobot(torch2.11+cu130) / openpi(JAX+Flax) / robobrain2_5 | **主力实验机，但磁盘紧张** |
| spark-d69d (100.81.101.18) | GB10 | krig-miner 占 96% GPU | 79%（剩 768G） | lerobot(CPU torch) / isaac / lekiwi / turing01 | 🟡 GPU 被占用，环境为 CPU 版 |
| spark-a8d2 (100.97.27.19) | GB10 | llama-server ×2 + isaacsim | 60%（剩 1.5T） | thesis / yolo-sop | ❌ 旧生产机，只读不动 |

**网络**：huggingface.co 直连不通（000），`hf-mirror.com` 可用（200），pip 用清华源可用。
所有实验都靠 `HF_ENDPOINT=https://hf-mirror.com` 跑通。

---

## 六、已完成的 DGX 实验（有产物可复核）

### 6.1 SmolVLA 预训练策略前向（spark-1fa0）

```bash
HF_ENDPOINT=https://hf-mirror.com \
/home/nvidia/miniconda3/envs/lerobot/bin/python -u experiments/scripts/smolvla_pretrained_forward.py
```

- 模型：`lerobot/smolvla_base`，450.05M 参数
- 输入：6 维 state + 3 路 256×256 相机 + 48 token 语言指令
- 输出：动作块 `(1, 50, 6)`，finite=True
- 性能：加载 20.4s，**前向 0.70s**（GB10 CUDA）
- 产物：`experiments/results/smolvla_forward_gb10.json`、`smolvla_run.log`

### 6.2 π0 官方架构测试（spark-1fa0）

```bash
cd /home/nvidia/openpi && HF_ENDPOINT=https://hf-mirror.com \
/home/nvidia/miniconda3/envs/openpi/bin/python -m pytest src/openpi/models/pi0_test.py -v
```

- 4 项全部 PASSED（5.85s）：
  - `test_pi0_full_finetune`
  - `test_pi0_gemma_lora`
  - `test_pi0_action_expert_lora`
  - `test_pi0_all_lora`
- 产物：`experiments/results/pi0_official_tests.log`

> 说明：这两项是**代码可加载、参数可前向、数值正确**的验证。
> 真机抓取、任务成功率、闭环控制**不在本次范围**。

---

## 七、下一步（按优先级，需要李老师拍板）

1. **LoRA 微调示范**：在 spark-1fa0 上用现成 SO-101 数据集对 SmolVLA 做一次最小 LoRA 微调（约 30 分钟–2 小时），留 loss 曲线 —— 这是"训练"二字的最低可信落地。
2. **LingBot-VLA v2 / GR00T N1.6 推理**：拉取权重做前向，扩到 4 个模型。
3. **闭源模型**：Spirit v1.5 / XR-1 / Thinker / Qwen-Drive 需联系厂商或等官方开源，不承诺。
4. **spark-d69d**：GPU 被 krig-miner 占 96%，按边界不终止他人进程；如要用需你确认。
5. **spark-1fa0 磁盘**：95% 仅剩 182G，拉大模型权重前需先清理或换 d69d。

---

## 附：仓库与凭据状态

- GitHub：`lemonbaby2` 已登录，可推送（rate limit 4998 剩余）
- Gitee：`li-zipeng123` 仓库存在，但 API 返回 401（缺 access token），推送需你提供 token
- 已有相关仓库：`vla-wm-vlm-course-pack`（六套课程+四实验）、`learn-world-model`、`lerobot`、`vla-pazhou`、`smol-course`

🦾 小钛
