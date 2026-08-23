Welcome to the **GE-Sim-V2-tour** wiki — 基于 GE-Sim 2.0 世界模型的 VLA 闭环仿真、场景泛化与策略自我进化实战文档库。

## 五阶段实战实录

1. **Stage 1 — Closed-Loop Rollout Guide**：基于 GE-Sim 2.0 + π₀.₅ + MiMo World Judge 的 VLA 闭环仿真基准评测（含完整踩坑纪要）
   → [[Stage-1-Closed-Loop-Rollout-Guide]]
2. **VLA ↔ World-Model Interaction Architecture**：VLA 与世界模型底层交互与控制回路的代码级解构专题
   → [[VLA-World-Model-Interaction-Architecture]]
3. **Stage 2 — Real2Edit2Real Scene Generation Guide**：Real2Edit2Real 3D 场景编辑与 46 个空间泛化场景批量衍生实录
   → [[Stage-2-Real2Edit2Real-Scene-Generation-Guide]]
4. **Stage 3 — Batch Simulation and Generalization Report**：46 场景批量闭环推演与空间泛化能力诊断报告
   → [[Stage-3-Batch-Simulation-and-Generalization-Report]]
5. **Stage 4 — RL in World Model Self-Improvement**：世界模型内 RWR 强化学习自我进化（OSR 30% → 80%）与物理失真反思
   → [[Stage-4-RL-in-World-Model-Self-Improvement]]
6. **Stage 5 — π₀.₅ RoboColiseum 线上评测实录**：Stage-1 策略接入 RoboColiseum 反向隧道线上评测的完整复盘（零样本跨本体，含 12 个踩坑纪要与 SKILL 校正表）
   → [[Stage5-PI0.5-Evaluation-Guide]]
7. **Stage 5 — Official Baseline 重跑实录**：换用官方 π₀.₅ baseline 权重在同两条赛道重跑（instruction 0.745 / manip 0.604），量化 in-domain 与跨域差距
   → [[Stage-5-Official-Baseline-Guide]]
8. **Stage 5 — Human Operations Guide**：线上评测的人类操作手册（如何查看进度、结果与榜单排名）
   → [[Stage-5-Human-Operations-Guide]]

## 快速开始

参见仓库根目录 [README.md](https://github.com/GimpelZhang/GE-Sim-V2-tour) 与各阶段一键入口脚本（`run_stage1.sh` ~ `run_stage5.sh`）。
