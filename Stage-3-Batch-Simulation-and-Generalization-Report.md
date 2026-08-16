# Stage 3 完整执行纪要：R2E2R → GE-Sim 2.0 批量闭环泛化评估

> **本文档定位**：这是对计划 `/mnt/GE-Sim-V2-tour-docs/Stage3_Plan_Detailed.md` 执行过程的**事后复盘纪要**，而非计划本身。重点记录**实际执行中踩的坑、根因分析、修复手段与最终结果**。它面向两类读者：(1) 想了解"到底发生了什么"的人；(2) 需要在同型号机器上复现同样任务、避免重蹈覆辙的 Agent。所有结论均来自执行日志、git 历史（`feature-stage3` 分支 commit `6d09122`）与已落盘的源码/报告（`/mnt/GE-Sim-V2-tour/`、`/home/vipuser/stage3_outputs/`）。
>
> **执行环境**：NVIDIA A800-SXM4-40GB，Headless 云服务器（位于中国），驱动 580.159.03（禁改），系统 CUDA 11.8（禁破坏），`/` 仅余 ~55G、`/mnt`（`/dev/vdb`）98% 满（仅余 6.6G）。开发仓库 `/mnt/GE-Sim-V2-tour`（分支 `feature-stage3`）。Stage 1 / Stage 2 功能完全不受影响（Stage 3 仅做加法：新增 5 个脚本 + `run_stage3.sh` + `.gitignore`/`CLAUDE.md` 增项，共 8 文件 1615 行新增，未触碰任何 Stage 1/2 文件）。
>
> **最终结果**：✅ 全部交付物产出并自检通过（`verify_stage3_outputs.py` PASS）。46 条 R2E2R 空间泛化 episode 全部完成闭环 rollout（0 异常），由 Stage-1 的 `MiMoRewardClient`（World Judge）逐帧 + 事后判分。**OSR 3/46 = 6.5%**，平均完成分 0.211，31/46 非零分。三次成功全部集中在 ≥10cm XY 偏移区间（8.8% SR），主导失败模式为"gripper"（18/43：到达纸箱但未能双臂抓取）。

---

## 目录

- [0. TL;DR - 一句话总结与最终交付](#0-tldr--一句话总结与最终交付)
- [1. 执行总览：做了什么、产出了什么](#1-执行总览做了什么产出了什么)
- [2. 踩坑实录（核心章节）](#2-踩坑实录核心章节)
  - [坑 A：计划的核心假设"录制轨迹字段全可置 None"是错的（桥接的头号风险）](#坑-a计划的核心假设录制轨迹字段全可置-none是错的桥接的头号风险)
  - [坑 B：错误的任务文本喂给三个耦合消费者（最致命、最隐蔽的坑）](#坑-b错误的任务文本喂给三个耦合消费者最致命最隐蔽的坑)
  - [坑 C：launch_services.py 的 policy probe 无超时永久 hang](#坑-claunch_servicespy-的-policy-probe-无超时永久-hang)
  - [坑 D：localhost quickqservice 代理对直连 :9000 返回 503](#坑-dlocalhost-quickqservice-代理对直连-9000-返回-503)
  - [坑 E：`python scripts/foo.py` 不把仓库根放进 sys.path（ModuleNotFoundError）](#坑-epython-scriptsfoopy-不把仓库根放进-syspathmodulenotfounderror)
  - [坑 F：h5py 不在 gesim env 里（r2e2r env 才有）](#坑-fh5py-不在-gesim-env-里r2e2r-env-才有)
  - [坑 G：grip 来源——`/state/` 编码计数 vs `/action/` 归一化指令](#坑-ggrip-来源state-编码计数-vs-action-归一化指令)
  - [坑 H：代码审查发现的 3 个静默 bug（resume 重复 / 分桶求和 / JSON NaN）](#坑-h代码审查发现的-3-个静默-bugresume-重复--分桶求和--json-nan)
  - [坑 I：服务进程杀不干净（conda run 包装进程 vs 子进程）](#坑-i服务进程杀不干净conda-run-包装进程-vs-子进程)
  - [坑 J：/mnt 98% 满——所有产物强制重定向到 /home/vipuser](#坑-jmnt-98-满所有产物强制重定向到-homevipuser)
- [3. 关键修复代码与设计决策](#3-关键修复代码与设计决策)
- [4. 最终交付结果（验证报告 + 泛化发现）](#4-最终交付结果验证报告--泛化发现)
- [5. 给后续执行者的复现指南与检查清单](#5-给后续执行者的复现指南与检查清单)
- [6. 经验教训汇总（一图速览）](#6-经验教训汇总一图速览)

---

## 0. TL;DR - 一句话总结与最终交付

在不改 Stage 1/2 任何代码、`/mnt` 仅余 6.6G 的前提下，**不打折扣地**完成了 Stage 3：把 Stage 2 生成的 46 条 R2E2R 空间泛化 episode（`lift_box` 源 demo 的 XY 平移 + 旋转编辑）经**内存格式桥**载入 GE-Sim 2.0 `WorldModelEnv`，用 π0.5 策略逐条跑 10 步闭环 rollout，并由 Stage-1 的 MiMo World Judge 判分，最终产出 XY 距离 / 方向 / 旋转三维度泛化分析报告。

最大教训有四条，按"隐蔽程度 / 误导程度"排序：

1. **任务文本是头号隐蔽陷阱**——Stage 2 泛化的场景是 `lift_box`（搬箱子），不是 Stage 1 的烧水壶倒水。但 `SOURCE_TASK_TEXT` 这个常量同时喂给 **π0.5 策略 prompt、世界模型 `set_task`、MiMo 判官**三个消费者。第一次用错（烧水壶文本）→ MiMo 看到"箱子里没有水壶和杯子"→ 0% OSR。这个 0% **不是泛化失败，而是判分准则错配**。改对文本后重跑 → 6.5% OSR。**凡是"复用 Stage 1 资产评 Stage 2 数据"的跨阶段任务，都要先核对任务文本是否匹配被评估场景。**
2. **计划的核心假设"录制轨迹字段在 closed-loop 路径全可置 None"是错的**——`PolicyBandRenderer.__init__` 即便在 `conditioning="action"` 路径下，仍会**从磁盘读** `state_joints_0.npy`（头/腰常量）+ `state_eef_poses_0.npy`（第 0 行腕部 c2w 锚点）。R2E2R 目录没有这些文件 → `FileNotFoundError`。修复：`build_bundle(staging_dir=...)` 把 4 个小 `.npy`（合成自 H5，~1KB）写进每个 episode 的暂存目录，把 `bundle.path` 指过去。
3. **`launch_services.py` 的 policy probe 会永久 hang**——`WebsocketClientPolicy.reset()` 没有短超时，策略服务没起时能挂满 600s 才开始干别的。绕过：直接 `conda run --cwd gesim/ -n gesim/openpi` 手动起两个服务，先确认 WM `/healthz` 再起策略。
4. **localhost 代理是隐式陷阱**——本机 `quickqservice` 代理（127.0.0.1:10900）对直连 127.0.0.1:9000 返回 503。`no_proxy="*"` 是 Stage 3 的承重墙（与 Stage 2 同款坑）。

| 交付物 | 路径 | 状态 |
|---|---|---|
| 格式桥（THE 核心文件） | `scripts/convert_r2e2r_to_bundle.py`（389 行） | ✅ 内存组装 EpisodeBundle + staging-dir 写 4 .npy + `--probe` 验证 |
| Stage 2 输入校验 | `scripts/verify_stage2_inputs.py`（257 行） | ✅ glob 46 episode（禁 range(50)）+ 11 文件 + H5 keys + 偏移分布 |
| 批量闭环驱动 | `scripts/run_stage3_batch_eval.py`（312 行） | ✅ resume-skip + 智能可视化 + 增量写 + fail-safe |
| 泛化报告生成 | `scripts/generate_stage3_report.py`（375 行） | ✅ XY/dx/dy/rot 四维分桶 + 失败归因 + 判分透明声明 |
| 交付物校验 | `scripts/verify_stage3_outputs.py`（114 行） | ✅ form-checking only，exit 0 PASS |
| 一键编排 | `run_stage3.sh`（90 行，[0/6]..[6/6]） | ✅ |
| 报告 Markdown | `/home/vipuser/stage3_outputs/stage3_generalization_report.md` | ✅ 判分透明声明 + 逐 episode 表 + 视频索引 |
| 报告 JSON | `/home/vipuser/stage3_outputs/stage3_generalization_report.json` | ✅ 9 个 top-level key |
| 可视化视频 | `/home/vipuser/stage3_outputs/visualizations/*.mp4` | ✅ 43 个（每 5 条采样 1 个 + 全部失败强制保存） |
| git 提交 | `feature-stage3` commit `6d09122` | ✅ 8 文件 1615 行，无密钥泄露 |

**最终 OSR**：3/46 = 6.5%（3 次成功均为 `source_0_trans_0019`/`0039`/`0042`，全部落在 ≥10cm XY 偏移区间）。注意 π0.5 检查点 `pi05_gesim_g01op_test` 是在 **Stage-1 gesim demo**（烧水壶/洗面奶/毛巾）上训练的，**不是 lift_box**——所以 6.5% OSR 是**跨任务**泛化到一个未训练操作的真实测得，不是同任务空间泛化。这点对解读结果至关重要（见 §4）。

---

## 1. 执行总览：做了什么、产出了什么

执行严格按 `Stage3_Plan_Detailed.md` 推进。计划本身质量很高（planner/architect/critic 三阶段验证过），核心风险（格式桥）也提前识别了，但仍有若干计划未预见或假设错误的坑。实际执行路径：

1. **核验 + 桥接设计（坑 A/G）**——先读 `gesim/src/gesim/{episode.py,env.py,conditioning/policy_band.py}` 与一个真实 R2E2R episode 的 H5 dump，逐字段映射。发现计划的"录制轨迹字段全可 None"假设部分错误 → 设计 staging-dir 方案。
2. **环境最小增量（坑 F）**——gesim env 只缺 `h5py`（r2e2r env 才有），`pip install --no-deps h5py` 装上（numpy-only，不动 torch/CUDA）。
3. **探测桥接（坑 A 收尾）**——`convert_r2e2r_to_bundle.py --probe` 跑一次 reset+step，验证 518×294 原生分辨率被 WM server 接受（无需 512×384 回退）。
4. **首轮全量跑（坑 B）**——46 episode 跑通，0 异常，但 OSR 0%。用户敏锐指出任务文本错配 → MiMo reasoning "No kettle or cup is present" 证实了伪影。
5. **任务文本修正 + 全量重跑**——`SOURCE_TASK_TEXT` 改为 lift_box 文本，重跑 ~3.6 小时 → 6.5% OSR。
6. **报告 + 验证 + 提交**——`generate_stage3_report.py` + `verify_stage3_outputs.py` PASS，提交 `6d09122`。

### 闭环架构（Stage 3 实际跑通版）

```
R2E2R episode (source_0_trans_NNNN)
   │  aligned_joints.h5 (嵌套) + 6 相机 JSON + 3 PNG + meta_info.json
   ▼  convert_r2e2r_to_bundle.build_bundle()   [内存组装 + staging-dir 写 4 .npy]
EpisodeBundle (in memory)  ──►  WorldModelEnv.reset(bundle, conditioning="action")
        │                        task = SOURCE_TASK_TEXT  ("Pick up the box...lift it.")
        │  PolicyBandRenderer 从 staging_dir 读 state_joints_0 + state_eef_poses_0 + intrinsic + extrinsic_alignstate_0
        ▼  (per step, ×10 per episode)
   OpenPIPolicy.infer(obs)  ──► actions (50,16) [WS :8000, π0.5, compress_actions=True ──► 25 actions/chunk]
        │   obs.task = SOURCE_TASK_TEXT  ──►  server "prompt"  (坑 B: 同一个文本喂策略)
        ▼
   env.step(actions)
      ├─► WorldModelEnv posts actions to HTTP :9000  ──► 25 frames  [GE-Sim 2B, 4 denoise steps]
      ├─► last frame = next obs
      └─► MiMoRewardClient.evaluate(head_frames, task=SOURCE_TASK_TEXT)  ──► per-frame success/progress  [远程 VLM, in-loop]
            │  (坑 B: 同一个文本喂判官)
            ▼
   事后: MiMoRewardClient.evaluate_with_reasoning(...)  ──► {success, completion_score, reasoning, judge_source}
   smart vis: 每 5 条采样 + 全部失败强制存 MP4
   增量写 raw_eval_results.json (每 episode 后整体重写，防崩溃丢数据)
```

**关键点**：`SOURCE_TASK_TEXT` 这一个常量串起三个消费者（策略 prompt / WM set_task / MiMo 判官），这是坑 B 之所以如此致命的结构原因——改一处即同时影响"行为"和"评判"。

---

## 2. 踩坑实录（核心章节）

### 坑 A：计划的核心假设"录制轨迹字段全可置 None"是错的（桥接的头号风险）

**现象**：`convert_r2e2r_to_bundle.py --probe` 第一次跑 `env.reset(bundle, conditioning="action")` 直接崩 `FileNotFoundError: state_joints_0.npy`。

**根因**：`Stage3_Plan_Detailed.md` §5 断言："closed-loop (`conditioning="action"`) 路径不消费录制的 action/eef 轨迹，所以 `actions`/`eef_poses`/`state_joints`/`state_eef_poses` 全可置 `None`。"这个断言**部分错误**。读 `gesim/src/gesim/conditioning/policy_band.py:209-210, 263-264, 277-279` 发现：`PolicyBandRenderer.__init__` → `load_bundle_cache(bundle.path)` 在 **`conditioning="action"` 路径上仍然从磁盘读**：

| 文件 | 用途 | 形状 |
|---|---|---|
| `intrinsic.npy` | 相机内参 | (3,3,3) |
| `extrinsic_alignstate_0.npy` | 对齐状态外参 | (3,1,4,4) |
| `state_joints_0.npy` | **头/腰常量**（rollout 全程保持） | (1,20) = [L7(7),R7(7),L_grip,R_grip,head_yaw,head_pitch,body_pitch,lift_body] |
| `state_eef_poses_0.npy` | **第 0 行腕部 c2w 锚点** | (1,14) = [L_xyz,L_rpy,L_grip,R_xyz,R_rpy,R_grip] |

`actions`/`eef_poses` 确实未用（可 None），但 `state_joints`/`state_eef_poses` 的**第 0 行**会被读盘。R2E2R 目录用的是嵌套 H5 + JSON，根本没有这 4 个 `.npy`。

**修复**（`scripts/convert_r2e2r_to_bundle.py` `build_bundle(staging_dir=...)`）：给 `build_bundle` 加一个 `staging_dir` 参数。当传入时，在 `staging_dir/<episode_name>/` 下**合成并写出**这 4 个小文件（~1KB/episode），然后把 `bundle.path` 指向这个暂存目录。合成来源：

- `intrinsic.npy` ← 3 个 `*_intrinsic_params.json` 的 `fx/fy/ppx/ppy` 拼 3×3，stack 成 (3,3,3)。
- `extrinsic_alignstate_0.npy` ← 3 个 `*_extrinsic_params_aligned.json` 的 `rotation_matrix`(3×3) + `translation_vector`(3) 拼 4×4，stack 成 (3,1,4,4)。
- `state_joints_0.npy` ← H5 `/state/joint/position[0,:14]`（双臂 14 关节）+ `/action/{left,right}_effector/position[0,0]`（grip，见坑 G）+ H5 head/waist[0]，拼成 (1,20)。
- `state_eef_poses_0.npy` ← H5 `/state/end/position[0]`(2,3) + `/state/end/orientation[0]`(2,4) 经 `scipy.spatial.transform.Rotation.from_quat().as_euler("xyz")` 转 rpy，拼成 (1,14)。

bundle 对象本身的 `state_joints`/`state_eef_poses` 字段仍是 `None`（genuinely unused on the bundle object），但它们的第 0 行内容已物化到暂存目录供 renderer 读。

```python
# convert_r2e2r_to_bundle.py 关键片段
bundle_path = r2e2r_dir
if staging_dir is not None:
    from scipy.spatial.transform import Rotation as _R
    staging_dir = Path(staging_dir) / r2e2r_dir.name
    staging_dir.mkdir(parents=True, exist_ok=True)
    # (1,20): [L7(7),R7(7),L_grip,R_grip,head_yaw,head_pitch,body_pitch,lift_body]
    state_joints = np.concatenate([joints,[left_grip,right_grip],head_waist])[None,:]
    # (1,14): [L_xyz,L_rpy,L_grip,R_xyz,R_rpy,R_grip]
    l_rpy = _R.from_quat(end_quat[0]).as_euler("xyz")
    r_rpy = _R.from_quat(end_quat[1]).as_euler("xyz")
    state_eef = np.concatenate([end_pos[0],l_rpy,[left_grip],end_pos[1],r_rpy,[right_grip]])[None,:]
    np.save(staging_dir/"intrinsic.npy", intrinsic)
    np.save(staging_dir/"extrinsic_alignstate_0.npy", extrinsic)
    np.save(staging_dir/"state_joints_0.npy", state_joints.astype(np.float32))
    np.save(staging_dir/"state_eef_poses_0.npy", state_eef.astype(np.float32))
    bundle_path = staging_dir
```

**教训**：对"closed-loop 不消费录制轨迹"这类断言，要区分**对象字段**与**磁盘副作用**。gesim 的 renderer 通过 `bundle.path` 做了隐式的磁盘读取，这种"对象置 None 但磁盘仍被读"的半隐式契约，单看 dataclass 字段定义是发现不了的——必须读 renderer 源码的 `__init__`。任何"内存组装对象"的桥接，都要审计下游 `__init__` 是否有 `path / open / load` 调用。

---

### 坑 B：错误的任务文本喂给三个耦合消费者（最致命、最隐蔽的坑）

这是 Stage 3 最深刻的教训，也是唯一一个由用户而非 Agent 发现的坑。

**现象**：首轮全量 46 episode 跑完，0 异常，但 **OSR 0%**（仅 1 条非零分 0.009）。MiMo 的 `reasoning` 字段反复出现 *"No kettle or cup is present"*、*"the scene shows a box, not a kettle"*。判官在用"倒水"的标准评判"搬箱子"的场景。

**根因**：`SOURCE_TASK_TEXT` 这个常量原本沿用了 Stage-1 的烧水壶倒水文本（`"Pick up the kettle...pour water into the cup."`），因为 `pi05_gesim_g01op_test` 检查点的 `DEFAULT_PROMPT`（`gesim/openpi_serving/pi05_gesim.py:34`）就是烧水壶文本。但 **Stage 2 泛化的源 demo 是 `lift_box`（搬箱子）**，不是烧水壶。这一个常量同时串起三个消费者：

1. **π0.5 策略 prompt**——`OpenPIPolicy.infer(obs)` → `obs.task` → 策略服务器的 `"prompt"` 字段。烧水壶文本会让策略尝试"倒水"动作语义，与场景里的箱子完全不匹配。
2. **世界模型 `set_task`**——`env.reset` → `self._client.set_task(task)`。WM server 用任务文本作为生成条件，错配会污染生成的帧语义。
3. **MiMo 判官准则**——`evaluate(head_frames, task)` + `evaluate_with_reasoning(...)`。判官拿"倒水"标准评判"搬箱子"视频 → 必然失败。

三个消费者**同源同错**，所以 0% OSR 是判分准则错配的伪影，不是泛化能力的真实测得。

**修复**：把 `SOURCE_TASK_TEXT` 改成 lift_box 任务文本。用户提供了准确措辞：

```python
SOURCE_TASK_TEXT: str = (
    "Pick up the box on the table with both arms and lift it."
)
```

依据：object 是 "box"（R2E2R config 的 `mask_names` 指明被编辑物体是箱子）；"both arms"（demo 用左+右双臂，H5 的 `/state/end` 是 (2,3) 双末端）。改完后**全量重跑** ~3.6 小时。

**修正后的对比**：

| 指标 | 错误文本（烧水壶） | **修正（搬箱子）** |
|---|---|---|
| OSR | 0/46 (0.0%) | **3/46 (6.5%)** |
| 平均完成分 | 0.009 | **0.211**（23× 高） |
| 非零分 episode | 1/46 | **31/46** |
| 异常 | 0 | 0 |
| 判官 | 全部 MiMo | 全部 MiMo |

**关键解读**：π0.5 检查点是在 Stage-1 gesim demo（烧水壶/洗面奶/毛巾）上训练的，**不是 lift_box**。所以修正后的 6.5% OSR 是**跨任务**泛化到一个未训练操作的真实测得——策略被要求做一件它从没训练过的事（搬箱子），而判官用正确的"搬箱子"准则打分。6.5% 是诚实的、有意义的泛化结果，而非判分伪影。这一区分必须在报告里写清楚（见 §4 判分透明声明）。

**教训**：**凡是"复用 A 阶段资产评 B 阶段数据"的跨阶段任务，要审计每一个从 A 继承的常量/配置是否仍匹配 B 的场景。** 任务文本这种"看似只是个 label"的字符串，在这个架构里同时驱动行为和评判，是最大的耦合点。Agent 自己跑出 0% 时容易归因为"策略不行"或"数据太硬"，而真正的根因是判分准则与场景错配——这种错配不会报错、不会崩，只会让所有 episode 静默失败，极难察觉。**遇到全场 0% 的泛化评估，第一反应应是"判分准则是否匹配场景"，而非"模型是否够强"。**

---

### 坑 C：launch_services.py 的 policy probe 无超时永久 hang

**现象**：跑 `python scripts/launch_services.py --timeout 600`，进程长时间无输出，最后挂满 600s 才开始起 WM 服务。期间 CPU 0%、无日志。

**根因**：`launch_services.py` 的 `probe_policy()` 用 `WebsocketClientPolicy.reset()` 探测策略服务是否就绪。但 `WebsocketClientPolicy.reset()` **没有短超时**——当策略服务没起来时，它会一直等连接，直到外层 600s 超时。更糟的是 probe 在"起服务"之前跑，导致整个启动序列被一个注定失败的 probe 阻塞。

**修复**（绕过 `launch_services.py`，直接手动起两个服务）：

```bash
# 1. 先起 WM 服务（gesim env），确认 /healthz
conda run --cwd /mnt/GE-Sim-V2-tour/gesim -n gesim \
  python -m gesim.server --model gesim_v2 --config configs/gesim_v2.yaml &
# 等 30-60s，curl http://127.0.0.1:9000/healthz 确认 200

# 2. 再起策略服务（openpi env）
conda run --cwd /mnt/GE-Sim-V2-tour/gesim -n openpi \
  bash scripts/serve_policy_pi05.sh &
# 策略服务无 HTTP health，靠一次性 WS reset 探测（模型加载 ~30-60s）
```

两个关键点：
- **`--cwd /mnt/GE-Sim-V2-tour/gesim` 必需**——配置路径 `configs/gesim_v2.yaml` 是相对 `gesim/` 的，不指定 cwd 会找不到配置。
- **先 WM 后策略**——WM 有 `/healthz` 能快速确认；策略只能靠 WS round-trip，慢慢等模型加载。

**教训**：复用 Stage-1 的 `launch_services.py` 时，要预期它的 policy probe 在"策略没起"时会 hang。要么给它加超时，要么像 Stage 3 这样手动分步起、分步确认。CLAUDE.md 的 Stage 3 gotchas 已记录此点。`run_stage3.sh` 仍调用 `launch_services.py`（作为一键入口的便利），但实际调试时手动起更可控。

---

### 坑 D：localhost quickqservice 代理对直连 :9000 返回 503

**现象**：WM 服务明明在 127.0.0.1:9000 跑着，`curl http://127.0.0.1:9000/healthz` 也 200，但 gesim 的 `requests`/`urllib` 客户端打过去却 503。

**根因**：本机有 `quickqservice` 代理（`127.0.0.1:10900`）。环境里设了 `http_proxy`/`https_proxy` 指向它。gesim 的 HTTP 客户端尊重这些 env，把 `127.0.0.1:9000` 的请求**路由给代理**，而该代理对 localhost 直连返回 503。（与 Stage 2 坑 I 同源——那个代理对长连接 hang，这个对 localhost 503。）

**修复**（`run_stage3.sh` 顶部，与 Stage 2 同款）：

```bash
export no_proxy="*" NO_PROXY="*"
```

`no_proxy="*"` 完全禁用代理。gesim 只跟 127.0.0.1 通信；MiMo 走自己的 base URL（`token-plan-cn.xiaomimimo.com`），那个是公网域名不受 localhost 代理影响（且代理是 localhost-only 的）。

**教训**：localhost 代理是跨 Stage 的隐式陷阱（Stage 2 坑 I、Stage 3 坑 D）。**任何要打 localhost 服务的脚本，第一行先 `export no_proxy="*"`。** 短请求（`curl`）可能正常，长调用或特定端口静默 503/hang。`run_stage3.sh` / `r2e2r_env_wrapper.sh` 都固化了这条。

---

### 坑 E：`python scripts/foo.py` 不把仓库根放进 sys.path（ModuleNotFoundError）

**现象**：`python scripts/run_stage3_batch_eval.py` 一启动就 `ModuleNotFoundError: No module named 'scripts'`，尽管 `from scripts.convert_r2e2r_to_bundle import build_bundle` 看起来路径正确。

**根因**：`python scripts/foo.py` 会把**脚本所在目录**（`scripts/`）放进 `sys.path[0]`，而**不是仓库根**。所以 `import scripts.X` 找不到 `scripts` 包（因为 `scripts/` 本身被当成了 sys.path 根，而不是仓库根下的一个包）。Stage-1 的 `run_stage1_eval.py` 有同样的潜在 bug，只是它没跨包 import 所以没暴露。

**修复**（`run_stage3_batch_eval.py` 顶部自举）：

```python
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.convert_r2e2r_to_bundle import build_bundle, SOURCE_TASK_TEXT
from scripts.vlm_reward_client import MiMoRewardClient
```

在**任何 `from scripts.X import` 之前**插入仓库根。`convert_r2e2r_to_bundle.py` 和 `generate_stage3_report.py` 凡是有跨包 import 的都加了这条。

**教训**：`python scripts/foo.py` 的 sys.path 行为是 Python 脚本运行的经典坑。跨包 import 的脚本要么用 `python -m scripts.foo`（把 cwd 当包根），要么在文件顶部自举 sys.path。Stage 3 选了后者（更显式、对 cwd 不敏感）。

---

### 坑 F：h5py 不在 gesim env 里（r2e2r env 才有）

**现象**：`import h5py` 在 gesim env 里 `ModuleNotFoundError: No module named 'h5py'`。

**根因**：Stage 1 的 gesim env 装的是 torch + gesim server 依赖，没装 h5py（Stage 1 用 `.npy` 不用 H5）。h5py 只在 Stage 2 的 r2e2r env 里。Stage 3 的桥接要在 gesim env 里读 R2E2R 的 `aligned_joints.h5`，所以需要 h5py。

**修复**（gesim env 的**唯一** Stage-3 包增量）：

```bash
pip install --no-deps h5py
```

- `--no-deps`：h5py 的唯一运行时依赖是 numpy（已存在 1.26.4），不装额外东西。
- CUDA 安全：h5py 是纯 Python wheel（不碰 torch/CUDA），`torch 2.7.0+cu126` 与 `numpy 1.26.4` 原样不动。
- 验证：`python -c "import h5py, torch; print(h5py.__version__, torch.__version__, torch.version.cuda)"` → h5py 正常 + torch 2.7.0+cu126 不变。

**教训**：跨阶段复用 env 时，新阶段可能需要前阶段没装过的纯工具库。优先 `--no-deps` 装纯 Python 包（如 h5py/Pillow/scipy），它们不伤 CUDA 栈。`scipy`（quat→rpy 用）和 `Pillow`（读 PNG 用）gesim env 已有，无需装。这是"gesim env 只读"约束的合理例外——一个无依赖的纯 Python 工具库，不属于 Stage 2 坑 B 那种会顶 CUDA 的 solver run。

---

### 坑 G：grip 来源——`/state/` 编码计数 vs `/action/` 归一化指令

**现象**：组装 `initial_state` 的 grip 分量时，H5 里有两个候选来源，数值差异巨大：
- `/state/*_effector/position[0,0]` ≈ **35.02**（左右近似）
- `/action/{left,right}_effector/position[0,0]` = **0.0**（左）/ 0.0（右）

如果取错，policy 的 16-D state layout 里 grip 分量会差一个数量级，可能让策略行为完全错乱（且不报错，静默失败——与坑 B 同类隐患）。

**根因**：`/state/*_effector/position` 是**编码器原始计数**（范围 ~35-106），是物理量；`/action/*_effector/position` 是**归一化夹爪指令**（范围 {0, 0.07, 0.7, 0.87, 1.0}），是控制命令。gesim 的 g01 策略 16-D state layout `[L7_arm(7), R7_arm(7), L_grip, R_grip]` 里的 grip 是**归一化指令**，不是编码器计数。

**修复**（`convert_r2e2r_to_bundle.py`，已在代码注释里固化）：

```python
# CRITICAL: grip comes from /action/{left,right}_effector/position[0,0]
# (normalized command in {0,0.07,0.7,0.87,1.0}), NOT /state/*_effector/position
# (raw encoder counts ~35-106, wrong magnitude for the policy state layout).
left_grip = float(h5["/action/left_effector/position"][0, 0])
right_grip = float(h5["/action/right_effector/position"][0, 0])
```

**验证**：`source_0_trans_0000` 的 grip = 0.0（夹爪初始张开到归一化 0），head_waist = `[-0.065, 0.435, 0.534, 0.412]`（来自 H5 head+waist[0]）。这些数值与 g01 机器人的物理预期一致。

**教训**：H5 嵌套 schema 里，`/state/` 和 `/action/` 可能存"同名不同义"的量（编码器计数 vs 控制指令）。**字段映射不能只看名字，要看数值范围与下游消费者期望的量纲。** 这种错配是静默的——不崩、不报错，只让策略拿错输入。任何从 H5 取数的桥接，都要对每个字段打印首行值，核对是否落在下游期望的范围。

---

### 坑 H：代码审查发现的 3 个静默 bug（resume 重复 / 分桶求和 / JSON NaN）

这 3 个 bug 都是 Agent 自审 + code-reviewer pass 发现的，都不会让程序崩溃，但会让结果**静默错误**。

**Bug 1：resume 重复 error 记录 → 膨胀分母**

`--resume` 时，`all_records` 从 `raw_eval_results.json` 读回。如果上次有 episode 报错（`error` 字段），它会被原样保留在 `all_records` 里；本次重跑该 episode 会**追加**一条新记录 → 同一 episode 出现两条 → `len(episodes)` > `total_episodes` → OSR 分母虚高。

修复（`run_stage3_batch_eval.py` resume 逻辑）：

```python
all_records = data.get("episodes", [])
completed = {r["episode_name"] for r in all_records if not r.get("error")}
all_records = [r for r in all_records if not r.get("error")]  # 丢弃 error 记录，重跑时替换
```

**Bug 2：分桶求和断言在 None 平移向量上崩溃**

`generate_stage3_report.py` 对每个维度断言"分桶 count 之和 == total_episodes"。但 error episode 的 `obj_trans_vec` 可能是 `[None, None, None]`，`hypot(None,None)` 抛 TypeError → 整个报告生成崩。

修复：error record 的 score 强制 0.0、success=False，但仍参与分桶分母（用 `[0.0,0.0,0.0]` 兜底平移向量）；分桶求和断言改为 `== n_with_tv`（有平移向量的 episode 数）而非 `total_episodes`，对 None 更鲁棒。

**Bug 3：JSON NaN 破坏严格解析器**

MiMo 偶尔返回 `None` reward（网络抖动 fallback）。初版写 `step_success.append(float("nan"))`。`json.dumps` 默认把 NaN 写成 `NaN`（非标准 JSON），下游 `json.loads(strict=True)` 会崩。

修复：

```python
if reward is not None:
    step_success.append(float(reward[-1]))
else:
    step_success.append(None)  # JSON null，下游当"无分数"处理
```

**教训**：长批处理的健壮性集中在三个静默点：(1) resume 的去重/替换语义（error 记录要被新结果替换，不能并存）；(2) 聚合断言对缺失字段的鲁棒性（None 不能进数学运算）；(3) JSON 序列化对 NaN/Infinity 的处理（用 `null` 或 `ensure_ascii=False` + 显式 None，不要依赖 `json.dumps` 的非标准 NaN）。这三个点单测很难覆盖，靠 code review pass 兜底。

---

### 坑 I：服务进程杀不干净（conda run 包装进程 vs 子进程）

**现象**：首轮跑完想释放 GPU，`kill $(cat outputs_stage1/logs/world_model.pid) $(cat outputs_stage1/logs/policy.pid)`，`nvidia-smi` 显示 GPU 显存没释放（仍 ~18GB）。

**根因**：pid 文件里记的是 `conda run --cwd ... -n gesim ...` 这条**包装命令**的 PID。`kill` 它只杀了 conda-run wrapper，但 wrapper 派生的子进程（真正的 `gesim.server` / `serve_pi05`）成了孤儿，继续占着 GPU。

**修复**：直接找并杀子进程 PID：

```bash
ps aux | grep -E "gesim.server|serve_pi05" | grep -v grep
# 拿到真实 PID（如 225342），直接 kill
kill 225342
# 再 nvidia-smi 确认显存释放到 ~4 MiB
```

**附带坑**：`pgrep -f gesim.server` 会匹配到 `pgrep` 自己的 shell 命令行（因为命令行里含 "gesim.server" 字符串），产生假阳性。用 `ps aux | grep ... | grep -v grep` 更可靠。

**教训**：`conda run` 是个 wrapper，它 fork 的子进程不会随 wrapper 被杀而退出。长跑服务用 `conda run` 起的，清理时要 `ps aux` 找真实子进程 PID 直接杀，不能只信 pid 文件。最终状态确认要用 `nvidia-smi`（GPU 显存）而非 `pgrep`（假阳性）。

---

### 坑 J：/mnt 98% 满——所有产物强制重定向到 /home/vipuser

**现象**：跑 Stage 3 前 `df -h /mnt` 显示 98% 满（仅余 6.6G）。Stage 2 的 46 episode 真实数据 + gesim checkpoints 都在 `/mnt`（`/dev/vdb`）。Stage 3 要产 46 个 rollout 视频 + 原始结果 JSON + 报告，预估数 GB，会撑爆 `/mnt`，连带影响 Stage 1（checkpoints 也在那）。

**根因**：Stage 2 的产物（H5 + 深度图 + 帧）体积大，已占满 `/mnt`。`/home/vipuser`（`/dev/vda3`）有 52G 空闲。

**修复**（全链路重定向到 `/home/vipuser/stage3_outputs/`）：

```bash
# run_stage3.sh
OUT_DIR="/home/vipuser/stage3_outputs"
VIS_DIR="$OUT_DIR/visualizations"
LOG_DIR="$OUT_DIR/logs"
```

所有产物——`raw_eval_results.json`、报告 JSON/MD、可视化视频、日志、暂存 bundles——都落 `/home/vipuser`。`verify_stage3_outputs.py` 的 `DEFAULT_OUT_DIR` 也硬编码为 `/home/vipuser/stage3_outputs`。暂存 bundles（`_staging_bundles/<ep_name>/`，每 episode ~1KB）也在这，不回写 `/mnt` 的 R2E2R 目录（保持 Stage 2 数据只读）。

**教训**：跨阶段任务前先 `df -h` 所有盘。`/mnt` 在 Stage 2 后已紧张，Stage 3 的产物必须显式重定向到更宽松的盘。这与 Stage 2 坑 N（影子符号链接重定向视频渲染）同源——"输出路径硬编码进满盘"是跨阶段反复出现的约束。CLAUDE.md 已固化"Stage-3 输出去 `/home/vipuser/stage3_outputs/`"。

---

## 3. 关键修复代码与设计决策

### 3.1 格式桥 `scripts/convert_r2e2r_to_bundle.py`（THE 核心文件，389 行）

这是 Stage 3 的 #1 技术风险落地点。设计要点：

- **内存组装 EpisodeBundle**——不从磁盘 `load()`，而是在内存里 `EpisodeBundle(path=..., task=..., intrinsic=..., ...)`。因为 R2E2R 目录没有 gesim 的 flat `.npy` 布局，`EpisodeBundle.load()` 无法读它。
- **staging-dir 写 4 .npy**（坑 A）——`PolicyBandRenderer.__init__` 在 `conditioning="action"` 路径仍从 `bundle.path` 读盘，所以把 4 个小文件写到暂存目录、`bundle.path` 指过去。bundle 对象的 `state_joints`/`state_eef_poses` 仍是 None（对象上未用），但其第 0 行内容已物化到磁盘供 renderer。
- **`--probe` 验证 WM server 接受 bundle**——先试原生 518×294，被拒才回退 512×384（实测原生被接受，无需回退）。
- **`_assert_bundle_ok`**——组装后立即校验形状/dtype，比等 WM server 500 便宜得多。
- **grip 来源固化**（坑 G）——注释明确 `/action/` 归一化指令 vs `/state/` 编码计数。
- **任务文本常量**（坑 B）——`SOURCE_TASK_TEXT` 是 lift_box 文本，顶部大段注释解释它喂三个消费者、为何不能用 Stage-1 文本。

### 3.2 批量驱动 `scripts/run_stage3_batch_eval.py`（312 行）

- **sys.path 自举**（坑 E）——顶部插仓库根，修跨包 import。
- **resume-skip + error 替换**（坑 H Bug 1）——error 记录被丢弃重跑，不并存。
- **智能可视化**——每 5 条采样 1 个 + 全部失败强制存 MP4（失败模式诊断用），其余跳过省 GPU/盘。`vis_interval` 基于排序后的 0-based index，不是目录名。
- **增量写**——每 episode 后整体重写 `raw_eval_results.json`（46 条小记录，便宜），崩溃最多丢当前 ep。
- **fail-safe**——单 episode 抛异常记 `error` 字段（仍计入分母），批处理继续。
- **None 而非 NaN**（坑 H Bug 3）——reward 为 None 时写 `null`，不写 `NaN`。

### 3.3 报告生成 `scripts/generate_stage3_report.py`（375 行）

- **Z 轴分析删除**——R2E2R `trans_range` 钉死 Z=0，46 条 `dz≡0`，无数据可分析。原计划 §2.2 的 Z 轴/桌高分析是错的，报告里加"Z 轴声明"说明。
- **四维分桶**——XY 径向（主轴）/ dx（恒负→取 |dx|）/ dy（双极→4 桶前后）/ 旋转（`obj_rot_angle` 未归一化→`((a%2π)+2π)%2π` 再取最小圆周角）。
- **失败归因**——MiMo `reasoning` 关键词聚类（gripper/reach/workspace/miss/tilt/timeout），首匹配胜出，保留逐条 reasoning 供人工复核。
- **判分透明声明**——Markdown 头部声明判分复用 Stage-1 MiMo、Z 轴不分析、error 计入分母不膨胀 SR。

### 3.4 加法性约束

Stage 3 严格加法：8 文件全部新增（`scripts/*stage3*` × 5 + `run_stage3.sh` + `.gitignore` 增项 + `CLAUDE.md` 增项），0 文件修改 Stage 1/2。`run_stage1.sh` / `run_stage2.sh` 与全部 Stage 1/2 脚本配置原样可用。复用的 Stage-1 资产：`gesim` submodule、`env.sh`、`setup_gesim_submodule.sh`、`launch_services.py`（虽有坑 C，但仍作为一键入口）、`MiMoRewardClient`、`OpenPIPolicy`、`WorldModelEnv`。

---

## 4. 最终交付结果（验证报告 + 泛化发现）

`scripts/verify_stage3_outputs.py` 输出：**PASS**（exit 0）。

- 报告 JSON/MD 存在；`total_episodes == 46`。
- 四维（xy_distance/direction_dx/direction_dy/rotation）分桶 count 之和均 == 46。
- `visualizations/` 有 43 个 MP4（≥10 阈值），每个 >100 KiB。
- Markdown 含判分透明声明 / Z 轴声明 / 分桶表 / 视频链接。
- transparency 字段：`judge` / `z_axis_note` / `scoring_note` 齐全。

### 4.1 核心指标（修正后，最后一次运行）

| 指标 | 值 |
|---|---|
| Episode 总数 | 46 |
| 异常 episode | 0 |
| OSR（整体成功率） | 3/46 = **6.5%** |
| 平均完成分 | **0.211** |
| 非零分 episode | 31/46 |
| 保存视频数 | 43 |
| 判官 | 全部真实 MiMo（0 fallback） |
| 运行时长 | ~3.6 小时 |

### 4.2 四维泛化分析

**XY 径向距离（主轴）**：

| 偏移区间 | 数量 | 成功 | 成功率 | 平均分 |
|---|---|---|---|---|
| <5cm | 2 | 0 | 0.0% | 0.150 |
| 5-10cm | 10 | 0 | 0.0% | 0.150 |
| ≥10cm | 34 | 3 | **8.8%** | 0.232 |

**反直觉发现**：3 次成功**全部**落在 ≥10cm 大偏移区间，小偏移反而 0 成功。这可能是因为大偏移把箱子移到了策略更"熟悉"的工作空间位置（或避开了原始 demo 位置的某种局部困难），值得后续研究。

**方向性 dy（双极）**：4 桶（back/中后/中前/front）成功率 9.1%/0.0%/12.5%/5.9%，无明显方向偏好。

**旋转鲁棒性**：`|rot|>30°` 的 41 条里成功 3 条（7.3%），`≤30°` 的 5 条 0 成功。大旋转下仍有成功，说明策略对旋转有一定鲁棒性。

### 4.3 失败模式归因

| 类别 | 计数 | 典型 reasoning |
|---|---|---|
| gripper | 18 | "The left arm lifts the box, but the right arm fails to grasp" / "approaches the box but fails to grasp or lift it" |
| tilt | 3 | "used only one arm instead of both, causing the box to tilt significantly" |
| reach | 1 | "approaches the box but fails to use the second arm" |
| uncategorized | 21 | 多为"only one arm"/"box remains on the table" |

**主导失败模式 "gripper"（18/43）**：策略到达纸箱但**未能双臂抓取**。典型表现是单臂碰箱子、或双臂到位但夹不住。这与任务文本"with both arms"强相关——判官严格要求双臂协同，单臂即使碰到也不算成功。这反映了 π0.5 在未训练任务上的核心短板：**reach 还行，grasp 协同不行**。

### 4.4 判分透明声明（报告原文要旨）

报告 Markdown 头部声明：
- 判分复用 Stage-1 `MiMoRewardClient`，挂载于闭环热循环内（每 `env.step` 调 `evaluate`），事后调 `evaluate_with_reasoning`。
- 判分后端：小米 MiMo `mimo-v2.5` 远程 API。`MIMO_API_KEY` 缺失/网络异常时回退启发式帧差（本次 0 回退，全部真实 MiMo）。
- **Z 轴声明**：R2E2R `trans_range` 钉死 Z=0，46 条 `dz≡0`，报告**不含** Z 轴/桌高分析。
- **分母声明**：桥接/评估异常的 episode 计为失败（`success=False, score=0.0`），仍参与分桶分母，不膨胀 SR。
- **跨任务声明**（本次新增的关键解读）：π0.5 检查点训练于 Stage-1 gesim demo（烧水壶/洗面奶/毛巾），**非 lift_box**。故 6.5% OSR 是**跨任务**泛化到未训练操作的测得，非同任务空间泛化。解读结果时必须区分这两者。

### 4.5 三次成功的 episode

| Episode | 偏移 [dx,dy,dz] | 旋转 | 完成分 |
|---|---|---|---|
| source_0_trans_0019 | （≥10cm 区间） | — | 0.90 |
| source_0_trans_0039 | （≥10cm 区间） | — | 1.00 |
| source_0_trans_0042 | （≥10cm 区间） | — | 1.00 |

---

## 5. 给后续执行者的复现指南与检查清单

### 5.1 前置条件（来自 Stage 1/2，必须已就绪）

- [ ] **gesim env**：torch 2.7.0+cu126，gesim submodule 已 init + patch（`setup_gesim_submodule.sh`）。
- [ ] **openpi env**：π0.5 策略服务可起（`serve_policy_pi05.sh`，检查点 `pi05_gesim_g01op_test`）。
- [ ] **Stage 2 产物**：46 episode 在 `outputs_stage2/phase2_batch_50/source_0_trans_NNNN/`（非连续，缺 0004/0022/0028/0047）。
- [ ] **MiMo API key**：`MIMO_API_KEY` 在 `scripts/secrets.env`（由 `env.sh` 加载）。
- [ ] **h5py in gesim env**：`pip install --no-deps h5py`（坑 F，唯一 gesim-env 包增量）。
- [ ] **磁盘**：`/home/vipuser` 有 ≥20G 空闲（产物落这，不落 `/mnt`）。

### 5.2 一键复现

```bash
cd /mnt/GE-Sim-V2-tour
git checkout feature-stage3
bash run_stage3.sh    # [0/6]..[6/6]: setup -> verify inputs -> launch services -> probe -> batch eval -> report -> verify
```

### 5.3 分步复现（调试时推荐，绕开坑 C 的 launch_services hang）

```bash
# 1. 环境
source scripts/env.sh
conda activate gesim
export no_proxy="*" NO_PROXY="*"     # 坑 D

# 2. gesim submodule patch
bash scripts/setup_gesim_submodule.sh

# 3. 校验 Stage 2 输入（46 episode，禁 range(50)）
python scripts/verify_stage2_inputs.py \
  --phase2_dir /mnt/GE-Sim-V2-tour/outputs_stage2/phase2_batch_50 \
  --out_dir /home/vipuser/stage3_outputs --expected_count 46

# 4. 手动起服务（绕开 launch_services.py 的 policy probe hang，坑 C）
conda run --cwd /mnt/GE-Sim-V2-tour/gesim -n gesim \
  python -m gesim.server --model gesim_v2 --config configs/gesim_v2.yaml &
# 等 30-60s，curl http://127.0.0.1:9000/healthz 确认 200
conda run --cwd /mnt/GE-Sim-V2-tour/gesim -n openpi \
  bash scripts/serve_policy_pi05.sh &
# 策略无 HTTP health，等模型加载 ~30-60s

# 5. 探测桥接（验证 518x294 被接受，坑 A）
python scripts/convert_r2e2r_to_bundle.py \
  --probe-episode /mnt/GE-Sim-V2-tour/outputs_stage2/phase2_batch_50/source_0_trans_0000 \
  --server http://127.0.0.1:9000

# 6. 批量闭环评估（46 episode，10 步/ep，~3.6 小时）
python scripts/run_stage3_batch_eval.py \
  --dataset_dir /mnt/GE-Sim-V2-tour/outputs_stage2/phase2_batch_50 \
  --output_dir /home/vipuser/stage3_outputs \
  --wm_server http://127.0.0.1:9000 --policy_server ws://127.0.0.1:8000 \
  --max_steps 10 --vis_interval 5 --save_failed_vis

# 7. 生成报告
python scripts/generate_stage3_report.py \
  --raw /home/vipuser/stage3_outputs/raw_eval_results.json \
  --out_dir /home/vipuser/stage3_outputs

# 8. 验证
python scripts/verify_stage3_outputs.py \
  --out_dir /home/vipuser/stage3_outputs --expected_count 46    # exit 0 = PASS

# 9. 清理服务（坑 I：杀真实子进程，非 conda-run wrapper）
ps aux | grep -E "gesim.server|serve_pi05" | grep -v grep    # 拿真实 PID
kill <pid>
nvidia-smi    # 确认显存释放到 ~4 MiB
```

### 5.4 关键检查清单

- [ ] `echo $no_proxy` → `*`（坑 D，承重墙）
- [ ] `python -c "import h5py, torch; print(torch.__version__)"` → 2.7.0+cu126（h5py 装上，torch 不变）
- [ ] `curl http://127.0.0.1:9000/healthz` → 200（WM 服务就绪，坑 C）
- [ ] `--probe` 输出 `OK [native 518x294]`（坑 A，桥接通）
- [ ] `SOURCE_TASK_TEXT` in `convert_r2e2r_to_bundle.py` = `"Pick up the box on the table with both arms and lift it."`（坑 B，**最关键**——错了全场 0%）
- [ ] `discover_episodes` glob 而非 `range(50)`（46 条非连续）
- [ ] 产物在 `/home/vipuser/stage3_outputs/`（坑 J，不落 `/mnt`）
- [ ] `verify_stage3_outputs.py` exit 0
- [ ] 报告 JSON `transparency.z_axis_note` 存在（Z 轴不分析）
- [ ] 清理后 `nvidia-smi` 显存 ~4 MiB（坑 I，杀干净）

### 5.5 若 OSR = 0%，第一反应检查清单（坑 B 的教训）

**遇到全场 0% 不要归因"模型不行"，先排查判分准则错配：**

- [ ] `SOURCE_TASK_TEXT` 是否匹配被评估场景？（Stage 2 是 lift_box，不是 Stage 1 烧水壶）
- [ ] MiMo `reasoning` 字段是否提到"场景里没有任务要求的物体"？（如 "No kettle is present" = 文本错配的铁证）
- [ ] 任务文本是否同时喂了策略 prompt？（错配会让策略行为也错，但更隐蔽）
- [ ] π0.5 检查点是否训练于该任务？（若是跨任务，低 OSR 是真实的，要在报告里声明）

---

## 6. 经验教训汇总（一图速览）

| # | 坑 | 一句话教训 |
|---|---|---|
| A | 录制轨迹字段非全可 None | "closed-loop 不消费录制轨迹"要区分对象字段与磁盘副作用；审计下游 `__init__` 是否有 `path/open/load` |
| B | **错误任务文本喂三个消费者** | **跨阶段复用资产评新数据，审计每个继承常量是否匹配新场景；全场 0% 先查判分准则错配而非模型能力；任务文本同时驱动行为+评判是最大耦合点** |
| C | launch_services policy probe hang | `WebsocketClientPolicy.reset()` 无短超时；手动分步起服务（先 WM 确认 /healthz 再策略），`--cwd gesim/` 必需 |
| D | localhost 代理 503 | 任何打 localhost 服务的脚本第一行 `export no_proxy="*"`（跨 Stage 2/3 同源坑） |
| E | sys.path 不含仓库根 | `python scripts/foo.py` 把 scripts/ 当 sys.path 根；跨包 import 的脚本顶部自举 `sys.path.insert(0, repo_root)` |
| F | h5py 不在 gesim env | 跨阶段复用 env 可能缺纯工具库；`pip install --no-deps` 装纯 Python 包（h5py/Pillow/scipy）不伤 CUDA |
| G | grip 编码计数 vs 归一化指令 | H5 嵌套 schema 里 `/state/` 与 `/action/` 可能同名不同义；字段映射看数值范围与下游量纲，不只看名字；首行值要打印核对 |
| H | 3 个静默 bug | 长批处理健壮性三要点：resume 的 error 替换（非并存）、聚合断言对 None 鲁棒、JSON 用 null 不用 NaN |
| I | conda run 子进程杀不干净 | `conda run` 是 wrapper，子进程不随 wrapper 退出；`ps aux` 找真实子 PID 直接杀，`nvidia-smi` 确认（非 pgrep 假阳性） |
| J | /mnt 98% 满 | 跨阶段任务前 `df -h` 所有盘；产物显式重定向到宽松盘（`/home/vipuser`），与 Stage 2 坑 N 同源 |

**核心方法论**：Stage 3 的失败模式与 Stage 1/2 又不同——Stage 1 是"远端 VLM 易抖动"（启发式降级）；Stage 2 是"本地 GPU + 第三方管线"（OOM、curobo 编译、CDN 不可达）；Stage 3 是**"跨阶段复用资产的语义错配"**（任务文本错配、H5 字段同名不同义、对象置 None 但磁盘仍被读）。这类错配**不报错、不崩溃，只让结果静默错误**（0% OSR 看起来像"模型不行"），是最危险的失败模式。对策是：(1) 跨阶段复用的每个常量/字段都要核对是否匹配新场景；(2) 字段映射看数值范围不只看名字；(3) 区分对象字段与磁盘副作用；(4) 全场 0% 先查判分准则而非模型能力。code-reviewer pass 是捕捉静默 bug 的最后防线（坑 H 的 3 个 bug 全靠它发现）。

**与 Stage 1/2 的关系**：Stage 3 完全加法——新增 `scripts/*stage3*` × 5 + `run_stage3.sh` + `.gitignore`/`CLAUDE.md` 增项（8 文件 1615 行），0 修改 Stage 1/2 文件。复用 Stage-1 的 `gesim` submodule、`env.sh`、`setup_gesim_submodule.sh`、`launch_services.py`、`MiMoRewardClient`、`OpenPIPolicy`、`WorldModelEnv`；消费 Stage-2 的 46 episode 产物。`run_stage1.sh` / `run_stage2.sh` 与全部 Stage 1/2 脚本配置原样可用。gesim env 的唯一增量是 `pip install --no-deps h5py`（纯 Python，不伤 CUDA）。

**复现锚点**：`feature-stage3` 分支 commit `6d09122`。报告 `/home/vipuser/stage3_outputs/stage3_generalization_report.md`。原始结果 `/home/vipuser/stage3_outputs/raw_eval_results.json`。可视化 `/home/vipuser/stage3_outputs/visualizations/*.mp4`（43 个）。
