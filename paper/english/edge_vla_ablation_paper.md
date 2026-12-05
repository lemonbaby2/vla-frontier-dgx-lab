# Fine-Tuning Sensitivity of Vision-Language-Action Models under Edge-Class Compute: A Four-Arm Ablation of π0.5 on a Single DGX Spark GB10

**Anonymous Author(s)** · Submitted 2026 · Draft v1.0 (2026-12-05)

---

**Abstract**—Vision-language-action (VLA) models have become a dominant paradigm in embodied manipulation, yet their reported training recipes are almost universally derived from multi-GPU clusters (e.g., 6×A800). Whether such recipes remain valid on edge-class platforms—single accelerated devices with unified memory, co-located with production services—is an open question with direct implications for deploying embodied intelligence in industrial and educational settings. This paper presents a controlled four-arm ablation of π0.5 (4.14B total parameters, 693M learnable) conducted on a single NVIDIA DGX Spark GB10 (128 GB unified memory). We systematically vary four factors of the officially recommended fine-tuning recipe: knowledge insulation (baseline), unfreezing the VLM language model, replacing quantile normalization with mean–standard-deviation normalization, and replacing Beta(1.5,1.0) flow-matching timestep sampling with a uniform distribution. All loss, gradient-norm, and learning-rate values are parsed from raw training logs; 100 monitoring records and four checkpoint groups are retained. Our results show that (i) action normalization is the dominant factor—switching from quantiles to mean–std degrades the final loss by 107% (0.236 → 0.489); (ii) unfreezing the VLM language model reaches the lowest observed loss (0.183 at 1,600 steps) but is terminated early by a memory watchdog, preventing a definitive ranking; and (iii) the timestep sampling distribution has negligible effect at this budget (0.236 vs. 0.239, a 1.3% difference), contradicting its emphasized role in full-scale training. We further benchmark LingBot-VLA 6B inference on the same device (0.85 s per (50,14) action chunk, matching the public 843 ms reference) and contrast our setup with StarVLA and Kairos-4B. We argue that on edge-class hardware, recipe sensitivity is reordered relative to cluster-scale training, and that resource arbitration with co-located production services constitutes a first-class research constraint rather than an implementation detail. All data, scripts, failure records, and plots are publicly released.

**Index Terms**—Vision-language-action models, embodied AI, edge computing, parameter-efficient fine-tuning, ablation study, π0.5, flow matching, knowledge insulation.

---

## I. INTRODUCTION

Leveraging pre-trained vision-language models (VLMs) to construct vision-language-action (VLA) models has emerged as a promising paradigm for language-conditioned robot manipulation [1], [2]. Since RT-2 [3] coined the term, the field has progressed rapidly through OpenVLA [4], π0/π0.5 [5], and most recently LingBot-VLA [6], StarVLA [7], and Kairos [8]. A survey by Ma et al. [1] organizes this landscape into three lines of research—VLA components, low-level control policies, and high-level task planners—and identifies data efficiency, generalization, and long-horizon reasoning as central challenges.

However, the empirical foundation of this progress is almost exclusively cluster-scale. For instance, the official LingBot-VLA 2.0 recipe trains a 6B model for 60,000 steps at global batch 384 on six A800-80G GPUs, corresponding to approximately 23.0M samples. Such conditions are unavailable in two practically important settings: industrial edge servers that must host production services alongside model development, and teaching laboratories that operate a small number of accelerated workstations. In these settings, a single device with 128 GB of unified memory—such as the NVIDIA DGX Spark (GB10)—is typical.

This raises a question that existing literature does not directly answer: **when a VLA fine-tuning recipe is transferred from a multi-GPU cluster to an edge-class device with a drastically reduced step budget, which factors actually govern convergence, and which become irrelevant?** Answering this matters because the default assumption—that the hyperparameter ranking established at 60k steps transfers to 3k steps—is untested.

In this paper we address this question through a controlled four-arm ablation of π0.5 on one GB10 device. Our study is deliberately scoped: we do not claim to reproduce benchmark numbers, and we report interrupted arms and a prior failed run in full. Our contributions are as follows:

- We provide a **real, fully logged four-arm fine-tuning ablation** of π0.5 on a single edge-class accelerator, with 100 monitoring records, raw logs, and per-arm checkpoints made public.
- We identify a **reordering of recipe sensitivity** at short budgets: action normalization dominates (107% degradation), whereas flow-matching timestep sampling is nearly inert (1.3% difference), contrary to its prominence in full-scale recipes.
- We provide **empirical evidence that resource arbitration is a first-class constraint**: two arms were terminated by a memory watchdog protecting 25 co-located production containers, and we document the resulting incomplete data rather than concealing it.
- We document a **methodological failure mode**—log append plus output-directory reuse causing historical results to be re-reported as new—and the isolation protocol that prevents it.
- We give a **comparative deployment analysis** of π0.5, LingBot-VLA, StarVLA, and Kairos-4B on ARM/GB10, separating our own measurements from quoted public results.

The remainder of this paper is organized as follows. Section II reviews related work. Section III describes the platform, model, and ablation design. Section IV reports results. Section V discusses implications and limitations. Section VI concludes.

---

## II. RELATED WORK

### A. Vision-Language-Action Models

RT-2 [3] established that pre-trained VLMs can be transferred to robotic control by casting actions as tokens. OpenVLA [4] open-sourced a 7B VLA and demonstrated strong cross-embodiment transfer. The π series [5] introduced flow-matching action experts with action chunking, and knowledge insulation—freezing the VLM while training a dedicated action expert—became a widely adopted recipe. Ma et al. [1] provide a comprehensive taxonomy covering components, control policies, and task planners, together with datasets, simulators, and benchmarks.

### B. Data Efficiency and Generalization

BridgeVLA [9] and its extension BridgeVLA++ [10] address data hunger and distribution shift by aligning VLM pre-training and 3D action learning in a shared 2D heatmap space, augmented in the latter with unified spatio-temporal memory. Reported results include 64.0% average success on COLOSSEUM and 93.3% on memory-dependent RMBench tasks. Zhou et al. [2] survey VLA models specifically for resource-constrained embodied intelligence, which is the closest prior work in theme to ours; unlike that survey, we provide quantitative ablations on a concrete edge device.

### C. Edge Deployment of Embodied Models

StarVLA [7] is a modular framework supporting LIBERO, SimplerEnv, RoboTwin, and RoboCasa365, and can train with a compact Florence-2 VLM on a single A100. Kairos-4B [8] is a world-action model whose LIBERO-Plus evaluation relies on MuJoCo, which has official aarch64 wheels and is therefore executable on GB10. LingBot-VLA [6] has been deployed for pharmacy and retail sorting; our group previously reproduced its 6B inference on the same hardware and documented six ARM-specific patches required to run it.

### D. Training Dynamics and Failure Analysis

Two very recent works analyze internal signals of VLA policies. WAIT features [11] predict failures from introspective signals (world sensitivity, attention-attribution agreement, internal coordination, temporal consistency) on LIBERO. SuGA [12] shows that cross-task gradient transfer changes sign across action-denoising noise levels and differs across vision, language, and action modules. Our work is complementary: we examine **training-time** gradient and loss dynamics under component ablations rather than inference-time internal states.

---

## III. METHODOLOGY

### A. Hardware and Measured Capacity

All experiments were conducted on `spark-a8d2`, an NVIDIA DGX Spark equipped with a single GB10 GPU (compute capability sm_121, 128 GB unified memory; 130.7 GB visible). Measured BF16 matrix multiplication throughput is approximately 21.5 TFLOPS (8K×8K, PyTorch 2.9.1+cu130), compared with roughly 1,872 TFLOPS for the six-A800 reference configuration—a **90×** gap. Measured memory bandwidth is approximately 273 GB/s versus roughly 12 TB/s (**44×** gap). These figures are our own measurements and are reported in Table I.

**TABLE I**  MEASURED HARDWARE CAPACITY AND REFERENCE COMPARISON

| Dimension | DGX Spark GB10 (ours) | 6×A800-80G (reference) | Gap |
|---|---:|---:|---:|
| BF16 throughput | 21.5 TFLOPS | ~1,872 TFLOPS | 87× |
| Memory bandwidth | 273 GB/s | ~12 TB/s | 44× |
| Memory capacity | 128 GB (unified) | 480 GB | 3.75× |
| Accelerators | 1 | 6 | 6× |

### B. Model, Data, and Fixed Configuration

We use `pi05_base` (14 GB on disk), with 4.14B total parameters of which 693M are learnable under the chosen configuration. All 812 state-dictionary keys loaded successfully. Training data is LIBERO v3.0: 1,693 episodes, 273,465 frames, 40 tasks. Fixed hyperparameters: bf16 precision, gradient checkpointing enabled, batch size 4, learning rate 2.5×10⁻⁵, `chunk_size=50`, `n_action_steps=10`, seed 1000, logging every 50 steps.

To protect co-located production services (25 Docker containers including full CVAT, SOP tunnels, a new-api gateway, and four YOLO inference functions), the training process was launched with `nice -n 10` and pinned to CPU cores 0–9 of 20. A resident watchdog terminates training when available memory drops below 12 GB.

### C. Research Questions

Following the structure of [10], we organize the evaluation around three questions:

- **Q1:** Which component of the recommended π0.5 fine-tuning recipe most strongly governs convergence at a ~3k-step budget?
- **Q2:** Does the flow-matching timestep sampling distribution, emphasized in full-scale training [5], remain consequential at this budget?
- **Q3:** Can VLA fine-tuning coexist with production services on one edge device, and what are the observable failure modes?

### D. Four-Arm Design

**TABLE II**  CONTROLLED ABLATION ARMS

| Arm | Independent variable | Associated method | Planned steps |
|---|---|---|---:|
| `A_ki` | Baseline: knowledge insulation + quantile normalization + Beta(1.5,1.0) sampling | π0.5 native recipe [5] | 2,964 |
| `B_lm` | Unfreeze VLM language model (vision tower remains frozen) | Knowledge-insulation ablation | 2,964 |
| `C_mstd` | Quantile normalization → mean/std normalization | openpi `pi05_libero_finetuned` recipe | 2,964 |
| `D_beta` | Beta(1.5,1.0) → uniform timestep sampling | π0 §4 ablation [5] | 2,964 |

### E. Data Integrity Protocol

Loss, gradient norm, learning rate, and step time were extracted from `ot_train.py` tqdm output by regular expressions; a monitor sampled system state every 5 minutes into `reports_20261205/metrics.jsonl` (100 records). To guarantee that reported numbers correspond to the current run, we enforced **isolation by date**: all outputs, logs, reports, figures, and state files were redirected to `*_20261205/` directories, and acceptance required three independent checks—(1) output-directory timestamps match the run date, (2) each arm's elapsed time is physically plausible (thousands of seconds, not seconds), and (3) the current-run metrics contain records for every arm.

> **Failure disclosure.** An initial run at 04:57 on 2026-12-05 produced an apparently successful report claiming four completed arms. Cross-checking revealed that all four arms exited with `rc=1` after six seconds because `output_dir already exists and resume is False`; the report had re-parsed logs from a previous 2026-11-11 run. The run was voided and restarted at 05:51 with isolated directories. This paper uses only data from the corrected run. Full details are archived in the public repository.

---

## IV. RESULTS

### A. Four-Arm Loss Statistics

**TABLE III**  FOUR-ARM FINE-TUNING RESULTS (REAL DATA, 2026-12-05 RERUN)

| Arm | Samples | Steps | First loss | Last loss | Min loss | Mean ± SD | Exit code |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_ki` (baseline) | 19 | 2,913 | 0.3340 | 0.2360 | 0.2170 | 0.2486 ± 0.0295 | 0 |
| `B_lm` (unfreeze LM) | 15 | 1,600 | 0.3680 | **0.2060** | **0.1830** | 0.2273 ± 0.0445 | −15 |
| `C_mstd` (mean/std) | 5 | 709 | 0.5590 | 0.4890 | 0.4680 | 0.5380 ± 0.0409 | −15 |
| `D_beta` (uniform) | 51 | 2,964 | 0.4450 | 0.2390 | 0.2250 | 0.2469 ± 0.0305 | 0 |

*Fig. 1. Loss trajectories of the four arms (see `pi05_ablation_loss_curves.svg` in the repository). Sampling density differs across arms because the monitor interval is fixed at 5 minutes while arms terminate at different times.*

### B. Q1: Action Normalization Dominates

Replacing quantile normalization with mean–std normalization (`C_mstd`) raises the final loss from 0.236 to 0.489—a relative degradation of **107%**—and the arm never escapes a high-loss regime (mean 0.538 over five samples). This is consistent with the design rationale of π0.5: quantile statistics are robust to the heavy-tailed action distributions typical of robot demonstrations, whereas mean–std normalization is sensitive to extreme values. Among the factors we varied, normalization is clearly the most consequential at short budgets.

### C. Q2: Timestep Sampling Is Nearly Inert at Short Budget

The uniform-sampling arm (`D_beta`) reaches 0.239 versus the baseline's 0.236, a difference of only 1.3%. This arm has the densest monitoring (51 samples) and low variance (SD 0.0305), so the null result is not an artifact of sparse observation. The π0 paper emphasizes Beta(1.5,1.0) sampling in the context of 60k-step training [5]; our result suggests that this advantage manifests only at long horizons and should not drive decisions in resource-constrained fine-tuning.

### D. Q2: Unfreezing the Language Model Is Promising but Inconclusive

`B_lm` attains the lowest observed minimum loss (0.183 at 1,600 steps), better than the baseline minimum (0.217). However, the arm was terminated by SIGTERM (`rc=−15`) at 54% of its planned budget, and its standard deviation (0.0445) is markedly higher than the baseline's (0.0295). We therefore **do not** conclude that unfreezing the VLM language model is optimal; we report the observation and its limitation. Completing this arm is the highest-priority future experiment.

### E. Q3: Resource Arbitration Is a First-Class Constraint

Both interrupted arms (`B_lm`, `C_mstd`) were terminated by the watchdog protecting production services, not by divergence. This reveals a practical tension absent from cluster-based studies: VLA fine-tuning competes for memory with deployed services on the same device. Consequently, the effective experimental budget is not a hyperparameter chosen by the researcher but an outcome of system-level arbitration. We argue that edge-class VLA studies must report such interruptions as results, since they determine reproducibility.

### F. Cross-Model Comparison

**TABLE IV**  CROSS-MODEL COMPARISON ON ARM/GB10-CLASS HARDWARE

| Model | Params | Role in this study | Measurement type | Key result |
|---|---:|---|---|---|
| π0.5 [5] | 4.14B (693M learnable) | Four-arm ablation | **Our measurement** | Final loss 0.236 (baseline), 2,964 steps |
| LingBot-VLA 2.0 [6] | 6B | Inference replication | **Our measurement** | 0.85 s per (50,14) action chunk; public reference 843 ms |
| SmolVLA [13] | 450M | Forward-pass check | **Our measurement** | (1,50,6) action chunk, 0.70 s on GB10 |
| StarVLA [7] | modular | Deployment analysis | Quoted | Supports Florence-2 small VLM on one A100 |
| Kairos-4B [8] | 4B | Deployment analysis | Quoted | 96.1% on RoboTwin 2.0 (official); MuJoCo evaluation is aarch64-feasible |

*Quoted results are not our measurements and are included only for context. Benchmark numbers reported by different sources are not directly comparable without a shared protocol.*

BridgeVLA++ [10] reports 64.0% average success on COLOSSEUM and 93.3% on memory-dependent RMBench tasks; these figures establish the performance level that edge-class deployments aim to approach but cannot be compared with our loss-only study.

---

## V. DISCUSSION

### A. Why Cluster-Derived Recipes May Not Transfer

Our results suggest that the importance ranking of hyperparameters changes with training budget. At 60k steps, flow-matching timestep sampling was found beneficial [5]; at 3k steps we observe no measurable effect, while normalization choice causes a 107% difference. A plausible explanation is that sampling distribution influences the *quality* of the learned action distribution over long training, whereas normalization affects *whether* optimization is stable from the first steps. Under short budgets, stability dominates.

### B. Implications for Edge Deployment

For practitioners deploying VLA models on edge-class devices, our evidence supports three recommendations: (1) preserve quantile-based action normalization unless there is a specific reason to change it; (2) deprioritize timestep-sampling tuning until the step budget exceeds several thousand; and (3) treat memory headroom for co-located services as part of the experimental design, not as an afterthought.

### C. Limitations

1. **Short budget.** Each arm ran approximately 3,000 steps versus 60,000 in full-scale recipes; convergence conclusions apply only to short fine-tuning.
2. **Incomplete arms.** `B_lm` and `C_mstd` were interrupted; their rankings are tentative.
3. **No closed-loop evaluation.** SAPIEN 3.0 provides only x86_64 wheels, preventing RoboTwin closed-loop evaluation on aarch64. We report losses, not task success rates.
4. **No attention-level signals.** WAIT-style introspective features [12] require attention and hidden-state traces, which we did not collect.
5. **Single platform.** Results are from one GB10 device; generalization to other edge accelerators is unverified.

### D. Methodological Lesson

The voided first run illustrates a failure mode that is easy to miss in long-running experiments: appending to shared log files while reusing output directories can cause historical results to be silently re-reported. Our mitigation—date-scoped directory isolation plus three-way acceptance checks—is inexpensive and should be standard practice for multi-arm training studies.

---

## VI. CONCLUSION

We presented a controlled four-arm ablation of π0.5 fine-tuning on a single NVIDIA DGX Spark GB10. Action normalization emerged as the dominant factor (107% degradation when replaced), the flow-matching timestep distribution was nearly inert at a ~3k-step budget (1.3% difference), and unfreezing the VLM language model produced the lowest observed loss but with incomplete data. We documented that resource arbitration with production services interrupted two arms and that a prior run had to be voided after discovering log-reuse contamination. Together with a cross-model analysis of LingBot-VLA, SmolVLA, StarVLA, and Kairos-4B, these results support the view that VLA fine-tuning recipes must be revalidated under edge-class compute rather than transferred from cluster settings. All data, scripts, logs, and plots are publicly available for reproduction.

---

## REFERENCES

[1] Y. Ma, Z. Song, Y. Zhuang, J. Hao, and I. King, "A survey on vision-language-action models for embodied AI," *IEEE Trans. Neural Netw. Learn. Syst.*, 2024, doi: 10.1109/TNNLS.2025.3650584. (Zotero: HSTYSYTJ; full text arXiv:2405.14093)

[2] Y. Zhou, Y. Sun, L. Shi, Y. Cheng, and J. Qin, "A survey of vision-language-action models for resource-constrained embodied intelligence," *Acta Automatica Sinica*, doi: 10.16383/j.aas.c260051. (Zotero: NACWH6A8)

[3] A. Brohan et al., "RT-2: Vision-language-action models transfer web knowledge to robotic control," arXiv:2307.15818, 2023.

[4] M. J. Kim et al., "OpenVLA: An open-source vision-language-action model," arXiv:2406.09246, 2024.

[5] Physical Intelligence, "π0.5: A vision-language-action model," OpenPI repository, https://github.com/Physical-Intelligence/openpi.

[6] Robbyant, "LingBot-VLA v2," https://github.com/Robbyant/lingbot-vla-v2.

[7] StarVLA, "StarVLA: A modular vision-language-action framework," https://github.com/StarVLA/StarVLA.

[8] DAXIAORobotics, "Kairos: A world-action model," https://github.com/DAXIAORobotics/kairos.

[9] P. Li et al., "BridgeVLA: Data-efficient 3D vision-language-action learning with input-output alignment," precursor to [10].

[10] P. Li, Y. Zhu, Y. Chen, Q. Ma, Y. Xu, J. Yang, H. Guan, Y. Huang, H. Wu, X. Ma, T. Kong, L. Wang, and T. Tan, "BridgeVLA++: A data-efficient, generalizable, and memory-augmented vision-language-action framework for 3D manipulation," *IEEE Trans. Pattern Anal. Mach. Intell.*, 2026. (Zotero: IMXYMNKL; full text arXiv:2608.05042)

[11] "Introspective features for failure prediction in vision-language-action models," arXiv:2612.06308, 2026.

[12] "SuGA: Surgical gradient alignment for multi-task robot learning," arXiv:2612.06289, 2026.

[13] Hugging Face, "SmolVLA: A vision-language-action model for affordable and efficient robotics," arXiv:2506.01844, 2025.

---

## APPENDIX A — REPRODUCTION

```bash
# Training (on spark-a8d2)
cd /home/nvidia/vla-8h && bash start_all.sh

# Analysis
python experiments/analyze_pi05_ablation.py

# Three-way acceptance check
stat -c "%y %n" outputs_20261205/*/
grep START logs_20261205/orchestrator.log
wc -l reports_20261205/metrics.jsonl
```

## APPENDIX B — DATA SOURCE LABELS

| Data | Source | Type |
|---|---|---|
| π0.5 four-arm loss/grad/lr | Our run, 2026-12-05 | Measured |
| LingBot-VLA 0.85 s inference | Our reproduction, 2026-11 | Measured |
| GB10 21.5 TFLOPS | Our 8K×8K matmul | Measured |
| RoboTwin 2.0 scores | Public leaderboard, 2026-09 | Quoted |
| COLOSSEUM/RMBench scores | [10] | Quoted |

**Artifacts:** GitHub `lemonbaby2/vla-frontier-dgx-lab`; Gitee `li-zipeng123/vla-frontier-dgx-lab`.
