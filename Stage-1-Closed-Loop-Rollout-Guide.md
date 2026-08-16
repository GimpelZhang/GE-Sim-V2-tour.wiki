# Stage 1 完整执行纪要：GE-Sim 2.0 + π₀.₅ 闭环仿真与评估 Demo

> **本文档定位**：这是对计划 `/mnt/GE-Sim-V2-tour-docs/Stage1_Plan_Detailed.md` 执行过程的**事后复盘纪要**，而非计划本身。重点记录**实际执行中踩的坑、根因分析、修复手段与最终结果**。它面向两类读者：(1) 想了解"到底发生了什么"的人；(2) 需要在同型号机器上复现同样任务、避免重蹈覆辙的 Agent。所有结论均来自执行日志、git 历史与已落盘的源码/报告（`/mnt/GE-Sim-V2-tour/`）。
>
> **执行环境**：NVIDIA A800-SXM4-40GB，Headless 云服务器（位于中国），驱动 580.159.03（禁改），系统 CUDA 11.8（禁破坏），`/` 仅余 ~57G。开发仓库 `/mnt/GE-Sim-V2-tour`（分支 `feature-stage1`）。
>
> **最终结果**：✅ 全部交付物产出并自检通过（`verify_outputs.py` exit 0）。3 个 demo 真实闭环跑通，27 次小米 MiMo `mimo-v2.5` 远程 VLM 语义判分（全 in-loop），耗时 ~739s。

---

## 目录

- [0. TL;DR — 一句话总结与最终交付](#0-tldr--一句话总结与最终交付)
- [1. 执行总览：做了什么、产出了什么](#1-执行总览做了什么产出了什么)
- [2. 踩坑实录（核心章节）](#2-踩坑实录核心章节)
  - [坑 A：中国网络环境 — 默认 PyPI / pytorch.org / HF xet 三线全堵](#坑-a中国网络环境--默认-pypi--pytorchorg--hf-xet-三线全堵)
  - [坑 B：检查点下载损坏 — curl `-C -` 断点续传 + 双下载器并发写](#坑-b检查点下载损坏--curl--c--断点续传--双下载器并发写)
  - [坑 C：MiMo 返回空内容 — chain-of-thought 吃光 token 预算](#坑-cmimo-返回空内容--chain-of-thought-吃光-token-预算)
  - [坑 D：世界模型服务启动 500 — 加速内核依赖缺失](#坑-d世界模型服务启动-500--加速内核依赖缺失)
  - [坑 E：openpi 子模块初始化失败 — nested gitlink 拉不到指定 commit](#坑-eopenpi-子模块初始化失败--nested-gitlink-拉不到指定-commit)
  - [坑 F：openpi 环境依赖地狱 — lerobot 版本错、numpy 2.x 冲突、regex 解析器崩](#坑-fopenpi-环境依赖地狱--lerobot-版本错numpy-2x-冲突regex-解析器崩)
  - [坑 G：后台进程管理 — kill 误伤当前 shell（exit 144）](#坑-g后台进程管理--kill-误伤当前-shellexit-144)
  - [坑 H：原始计划与源码不符的 10 处假设（执行前已修订，列出最致命的）](#坑-h原始计划与源码不符的-10-处假设执行前已修订列出最致命的)
- [3. 关键修复代码与设计决策](#3-关键修复代码与设计决策)
- [4. 最终评估结果（真实 MiMo 语义判分）](#4-最终评估结果真实-mimo-语义判分)
- [5. 给后续执行者的复现指南与检查清单](#5-给后续执行者的复现指南与检查清单)
- [6. 经验教训汇总（一图速览）](#6-经验教训汇总一图速览)

---

## 0. TL;DR — 一句话总结与最终交付

在位于中国、`/` 盘紧张、驱动/CUDA 双禁改的 Headless A800 上，**不打折扣地**完成了 GE-Sim 2.0 世界模型 + OpenPI π₀.₅ 策略的闭环仿真 demo，并用小米 MiMo `mimo-v2.5` 远程 VLM 作为"World Judge"实现了**全 in-loop 逐帧语义判分**（符合官方 `RewardClient` Protocol）。最大教训是：**下载基础设施在中国网络下是头号风险源**（默认镜像全堵 + 断点续传损坏 + 双下载器并发冲突三重叠加），其次是**远程 VLM 的隐式 chain-of-thought 会吃光 token 预算导致空响应**。

| 交付物 | 路径 | 状态 |
|---|---|---|
| 三视角拼接视频 ×3 | `outputs_stage1/demo_00{0,1,2}/rollout_multiview.mp4` | ✅ 各 2.4-2.9MB，200 帧 |
| 评估报告 JSON | `outputs_stage1/stage1_eval_report.json` | ✅ 3 条记录，全字段齐 |
| 评估报告 Markdown | `outputs_stage1/stage1_eval_report.md` | ✅ 透明声明 + 表格 + reasoning |
| World Judge 实现 | `scripts/vlm_reward_client.py`（`MiMoRewardClient`） | ✅ `isinstance(_, RewardClient)==True` |
| 编排脚本 | `scripts/{env.sh,launch_services.py,test_mimo_api.py,run_stage1_eval.py,verify_outputs.py,download_checkpoints_v2.py}` | ✅ |
| 一键入口 | `run_stage1.sh` | ✅ |
| 配置修改 | `gesim/configs/gesim_v2.yaml`（`sparge_attention: false`） | ✅ |
| git 提交 | `feature-stage1` 分支 4 提交 + 子模块 1 提交 | ✅ 无密钥泄露 |

**最终判分**：demo_000 ✅ success（0.90，抓壶倒水完成）；demo_001 ❌ fail（0.00，抓错物体抓成了薯片袋）；demo_002 ❌ fail（0.30，抓到毛巾但未执行擦拭）。判分器来源全部为 `MiMo-mimo-v2.5 (World Judge)`（真实语义，非启发式）。

---

## 1. 执行总览：做了什么、产出了什么

执行严格按 `Stage1_Plan_Detailed.md` 的 6 个 Step 推进，但每个 Step 几乎都遇到计划未预见的环境问题。以下是实际执行路径：

1. **Step 0 — 环境导出与磁盘卫生**：写 `scripts/env.sh`，把 `HF_HOME`/`PIP_CACHE_DIR`/conda envs 全导到 `/mnt`；MiMo 配置（`MIMO_BASE_URL`/`MIMO_MODEL_NAME`）入 env，`MIMO_API_KEY` **绝不入文件**（单独放 gitignored 的 `scripts/secrets.env`）。
2. **Step 1 — 仓库与双 conda 环境**：`gesim` 以 git submodule 集成（含 nested `third_party/openpi`）；建两个环境——`gesim`(py3.10, torch 2.7.0+cu126) + `openpi`(py3.11, torch 2.7.1+cu126, transformers 4.53.2)。
3. **Step 2 — 检查点下载**：8 文件、12.25GB。这步是全流程耗时最长、踩坑最多的环节（见坑 A/B）。
4. **Step 3 — 后台服务**：`launch_services.py` 启动 WM(HTTP:9000)+策略(WS:8000)，就绪探测。
5. **Step 3.5 — MiMo 预检**：`test_mimo_api.py` 用 4 帧假数据探活，提前暴露 token 预算问题（见坑 C）。
6. **Step 4 — 闭环推演**：`run_stage1_eval.py` 镜像 `examples/closed_loop.py`，挂 `MiMoRewardClient` 全 in-loop，跑 3×8=24 步 + 3 次事后 reasoning。
7. **Step 5/6 — 报告与自检**：生成 JSON/MD，`verify_outputs.py` 全检。

**实际执行总耗时**：环境构建 ~1.5h（含网络等待）、检查点下载 ~2h（含损坏重下）、闭环推演 ~739s（12min，27 次远程调用）。

---

## 2. 踩坑实录（核心章节）

> 这是本文档最重要的部分。每个坑都记录：**现象 → 误判 → 真正根因 → 修复**。后续执行者照此可大幅缩短踩坑时间。

### 坑 A：中国网络环境 — 默认 PyPI / pytorch.org / HF xet 三线全堵

**现象**：几乎所有 `pip install` 与 HF 下载都异常缓慢。
- `pip install torch` 从 `download.pytorch.org` 跑了 2+ 小时，速度在 **38KB/s - 768KB/s** 之间反复横跳。
- HF 默认 xet 通道（`us.aws.cdn.hf.co`）"connection struggling"，11 分钟才下了 245MB。

**误判**：一开始以为是机器 I/O 或 conda 问题，反复重试无果。

**真正根因**：服务器位于中国，到国际 CDN 的链路质量极差，这是基础设施层面的硬约束，与代码无关。

**修复**：三条镜像分流，速度从 38KB/s 跃升到 **9.9MB/s**（约 250 倍）：
- **pip**：切换清华 TUNA 镜像 `pypi.tuna.tsinghua.edu.cn`。
- **torch wheel**：仍用 pytorch.org（TUNA 可能无 cu126 变体），但接受其慢——这是唯一无法镜像的环节。
- **HF 检查点**：用 `hf-mirror.com`（其 resolve URL 会 302 重定向到 `huggingface.co` 的 CDN，但该路径比 xet 稳定）。

**给后续者的关键启示**：**先验网络，再开下载**。在中国机器上，第一步就该配好镜像，否则会浪费数小时。

---

### 坑 B：检查点下载损坏 — curl `-C -` 断点续传 + 双下载器并发写 ⚠️ 最严重

这是整个 Stage 1 中**最难定位、耗时最长**的坑，文件 `model.safetensors`（4.27GB）反复损坏，下载到 1400MB 后缩回 1042MB，再下又缩。

**现象**：用 `curl -C -` 断点续传下载 WM 检查点，文件反复"长大又变小"：
```
1703MB -> 1042MB   # 第一次缩水
1405MB -> 1220MB   # 第二次缩水
```
最终下完的文件校验不对、加载报错。

**误判 1（耗时最久的弯路）**：以为是 curl 的 `-C -` 偶发 bug，换了 `wget -c`、加了 `--retry`，依旧损坏。

**真正根因 — 双重 bug 叠加**：

1. **curl `-C -` 的致命缺陷**：`hf-mirror.com` 的文件 resolve 会 302 重定向到 `huggingface.co` → CDN。该 CDN 在断点续传时**间歇性返回 `200`（整文件）而非 `206`（部分内容）**。`curl -C -` 收到 200 后会**从字节 0 重新开始写**，把已有内容截断覆盖。这是文件"缩水"的直接原因。
2. **双下载器并发写（隐藏的杀手）**：执行过程中曾用 v1 脚本 `download_checkpoints.py`（PID 75628）启动下载，后改用 v2 脚本 `download_checkpoints_v2.py`。我以为已经 `kill` 掉 v1，**实际上只 kill 了 bash 包装进程，Python 主进程仍在运行**——它持续用 curl `-C -` 截断文件，而 v2 在 append，两个进程交替写同一文件，导致文件大小反复横跳。

**修复（三步）**：

1. **杀干净所有相关进程**：`ps aux | grep -E 'curl|download_checkpoints'` 找出全部 4 个 PID（75628、80354、80451、80393），逐一 `kill -9`。
2. **删除损坏文件**：`rm` 掉 4.27GB 的半成品，从 0 开始。
3. **写 v2 下载器**（`scripts/download_checkpoints_v2.py`）替代 curl，核心设计：
   - **8MB 固定块 Range 请求**：每次只请求 `bytes=have-(have+8M-1)`。
   - **仅在 HTTP 206 时 append**：收到 200（服务器忽略 Range）则 `raise RuntimeError` **拒绝写入**，绝不覆盖。
   - **从已有文件大小断点续传**：`dest.stat().st_size` 即偏移。
   - **CDN URL 过期（403）自动重新解析**。
   - **单独、独占运行**：用 `nohup python3 -u ... > log 2>&1 &`（**不** pipe 到 tail），保证日志实时 flush 供监控识别完成。

**验证**：v2 独占下载完成后，WM `model.safetensors` 字节数精确等于 4265803768，加载无误。

**给后续者的关键启示**：
- **curl `-C -` 在会 302 重定向的镜像上不可靠**——CDN 返回 200 会截断。务必用显式 Range 请求 + 仅 206 才写。
- **换下载脚本前，先 `ps` 确认旧进程真的死了**——`kill <bash-pid>` 不会杀死其 fork 的 python 子进程。这是踩坑最久的原因。

---

### 坑 C：MiMo 返回空内容 — chain-of-thought 吃光 token 预算 ⚠️ 最隐蔽

**现象**：`test_mimo_api.py` 预检报 `no JSON object found in response`。打印 MiMo 返回的 `content` 字段，发现是**空字符串**。但 HTTP 200，模型明明在跑。

**误判**：一开始以为是 prompt 不对、JSON 解析正则太严格，反复调 prompt 与解析逻辑，均无效——因为根本没有 content 可解析。

**真正根因**：小米 MiMo `mimo-v2.5` 是**全模态推理模型**，会在给出最终答案前，先输出一段 **chain-of-thought 的 `reasoning_content`**（实测约 462 tokens）。而我把 `max_tokens` 设成了 **256**——这个预算被 reasoning_content 完全吃光，真正的 JSON 答案**根本没机会生成**，`content` 字段为空。

**修复**：`vlm_reward_client.py` 中 `"max_tokens": 256 -> 2048`。一条改动，预检立刻返回真实语义判分（"successfully picked up the kettle..."）。

**代码位置**（`scripts/vlm_reward_client.py`，已加注释防后人重蹈）：
```python
"temperature": 0.1,
# MiMo emits a chain-of-thought "reasoning_content" before the final
# answer; with a short limit the reasoning consumes all tokens and the
# actual JSON never appears (empty content). 2048 leaves room for both.
"max_tokens": 2048,
```

**给后续者的关键启示**：
- **OpenAI 兼容不等于行为相同**。MiMo 这类带显式推理链的模型，`max_tokens` 要按"reasoning + answer"总长设，而非按答案长设。
- **遇到"空 content 但 HTTP 200"，第一时间怀疑 token 预算被前置内容吃光**，而非怀疑 prompt/解析。
- 预检脚本（`test_mimo_api.py`，用 4 帧假数据探活）的价值在此体现——它在正式 rollout 前就暴露了这个问题，避免了 27 次真实调用全部静默失败。

---

### 坑 D：世界模型服务启动 500 — 加速内核依赖缺失

**现象**：WM 服务 `python -m gesim.server` 启动后，`/healthz` 返回 500，日志报 ImportError。连续两个不同的 ImportError。

**根因与修复（两连击）**：

1. **`ImportError: liger-kernel is required`**：`gesim_v2.yaml` 配置 `liger_norm: true`，需要 `liger-kernel`。`pip install liger-kernel`（0.8.1，经 TUNA）。重启服务，过。
2. **`ModuleNotFoundError: No module named 'spas_sage_attn'`**：`sparge_attention: true` 需要 `SpargeAttn`（spas_sage_attn），**该包不在 PyPI 上**，无法 pip 安装。

**对坑 2 的修复**：按计划风险 #2 的预案——`sparge_attention` 是可选加速内核，关闭后回退到 `torch.nn.functional.scaled_dot_product_attention`（SDPA），**仍可运行，只是更慢**。改 `gesim/configs/gesim_v2.yaml`：
```yaml
sparge_attention: false   # 原 true；SpargeAttn 不在 PyPI，回退 SDPA
```
提交为 `42502da`（主仓）+ `d711620`（子模块）。其余可选内核 `liger_layernorm`/`triton_rope` 保持 `true`（其依赖可装）。

**给后续者的关键启示**：GE-Sim-V2 的加速内核（sparge/liger/triton/flash-attn）**全是可选的**，`docs/installation.md` 明确可关。遇到任一 ImportError，先查 config 把对应 flag 设 `false`，**不要卡在装内核上**（尤其 SpargeAttn 根本装不上）。

---

### 坑 E：openpi 子模块初始化失败 — nested gitlink 拉不到指定 commit

**现象**：`git submodule update --init --recursive` 拉 `third_party/openpi` 时报 "needs a separate revision"，无法获取该 gitlink 指向的特定 commit。

**根因**：openpi 是 nested submodule（submodule 内的 submodule），gitlink 指向一个浅克隆拿不到的旧 commit。

**修复**：放弃 submodule 自动初始化，改用**直接浅克隆 + 精确 fetch**：
```bash
git clone --depth 1 https://github.com/.../openpi.git third_party/openpi
git fetch --depth 1 origin c23745b5ad24e98f66967ea795a07b2588ed6c79
git checkout FETCH_HEAD
```
踩过的二级坑：中途 git submodule tracking **把目录清空过一次**（因为 submodule 状态未登记），需重新克隆并确保 `.gitmodules` 状态稳定后再操作。

**给后续者的关键启示**：nested submodule 在浅克隆场景下不可靠；对固定 commit 的 nested repo，直接 `clone --depth 1` + `fetch --depth 1 <commit>` + `checkout FETCH_HEAD` 最稳。

---

### 坑 F：openpi 环境依赖地狱 — lerobot 版本错、numpy 2.x 冲突、regex 解析器崩

openpi 策略服务环境（`openpi`, py3.11）的依赖是全流程最碎的，三个独立 bug 串联：

1. **`lerobot 0.3.3`（PyPI 版）API 完全不对**：`import` 后没有 `lerobot.common`，openpi 期望的是 **0.1.0 版**（来自 git commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`）。卸 PyPI 版，装 pinned git commit。
2. **lerobot 装好后又拽进 `numpy 2.4.6`**：破坏了 openpi 要求的 `numpy<2`（与 transformers 4.53.2 不兼容）。需 `pip install "numpy<2"` 重新钉回 1.26.4。
3. **torch 安装报 `No matching distribution found for regex!=2019.12.17`**：pip 解析器在某依赖链上对 `regex` 包的处理出错。修复：**先单独 `pip install regex`，再装 torch**，绕开解析顺序问题。

**给后续者的关键启示**：openpi 的依赖链对版本极度敏感，**严格按 `openpi_serving/README.md` 的 pinned 版本**（transformers 4.53.2、numpy<2、lerobot 0.1.0 pinned commit），且安装顺序有讲究（regex 先于 torch）。

---

### 坑 G：后台进程管理 — kill 误伤当前 shell（exit 144）

**现象**：用 `pkill` 或 `kill` 清理后台 WM/策略服务时，**当前执行 shell 被一起杀掉**，报 exit 144（128+16=SIGTERM）。命令序列中断。

**根因**：WM/策略服务是用 `&` 后台启动的，与当前 shell 处于**同一进程组**；`pkill`/`kill` 按进程组发信号时，把整个组（含当前 shell）一并干掉。

**修复**：
- 服务用 `setsid ... &` 启动，**脱离当前会话**进入独立 session。
- 清理时 `kill -9 <具体PID> &`（带 `&` + `sleep`），按 PID 精确杀，不按进程组杀。
- PID 都写入 `outputs_stage1/logs/*.pid`，`run_stage1.sh` 第 4 步按 PID 文件清理。

**给后续者的关键启示**：在自动化脚本里管理后台服务，**务必 `setsid` 隔离 + 按 PID 精确 kill**，别用 `pkill`。

---

### 坑 H：原始计划与源码不符的 10 处假设（执行前已修订，列出最致命的）

`Stage1_Plan_Detailed.md` 的 §2 表已实读源码修了 10 处。这里只列**若不修会直接导致脚本崩溃**的 4 处（其余是路径/命令名错误，影响小）：

| # | 计划原写法 | 真实源码 | 不修的后果 |
|---|---|---|---|
| 1 | `obs, rewards, done, info = env.step(...)` | `obs, reward, state, info`（**无 done**） | 解包报 `ValueError`，闭环直接崩 |
| 2 | `env.frames[:, 0]` 取 head 帧 | `env.frames` 是 `(T,3,V,H,W)` float32；`[:,0]` 取的是 **axis-1 RGB 通道**，得 `(T,V,H,W)` float32，不符 `RewardClient` 协议要求的 `(T,H,W,3) uint8` | `cv2.imencode` 报错 / 判分维度错 |
| 3 | `RewardResult` 用 `NamedTuple` | 真实是 `@dataclass(frozen=True)`（`base.py:11`） | 返回类型不符，协议校验不过 |
| 4 | `python -m gesim.server --model_path <ckpt>` | 无 `--model_path`，检查点写在 `configs/gesim_v2.yaml` 的 `checkpoint:` 字段 | 服务启动报 unknown arg |

**修复**：`run_stage1_eval.py` 用 `head_view_frames(env.frames)`（`gesim/types.py:63-69`）正确提取 head 视图；`RewardResult` 用 dataclass；服务启动用 `--model + --config`。

**给后续者的关键启示**：执行任何基于"二手计划"的任务前，**必须实读源码核对 API 签名**（尤其是返回元组的解包）。计划文档会过时，源码不会。

---

## 3. 关键修复代码与设计决策

### 3.1 World Judge 实现：`MiMoRewardClient`（`scripts/vlm_reward_client.py`）

这是 World Judge 概念的开源落地。设计要点：

- **符合官方 `RewardClient` Protocol**（`@runtime_checkable`，`gesim/rewards/base.py:24`）：模块末尾 `assert isinstance(MiMoRewardClient(), RewardClient)` 作为加载期契约校验，保证符合协议。
- **两个入口**：
  - `evaluate(head_frames, task) -> RewardResult`：协议方法，被 `env.step` 在闭环内逐帧调用。降采样 4 帧送 MiMo，返回 `(T,)` float32 的 success/progress。
  - `evaluate_with_reasoning(head_frames, task) -> dict`：扩展方法（非协议），rollout 后调用，返回 `{success, completion_score, reasoning, judge_source}` 供报告。
- **网络鲁棒性**：`_query_mimo` 区分**网络类错误**（`ConnectionError`/`Timeout`/5xx → 回退启发式帧差，reasoning 标 `[Fallback-NetErr]`）与 **API 逻辑错误**（4xx/JSON 解析失败 → 返回 0.0）。**绝不抛异常**，避免远程抖动中断闭环。
- **JSON 解析鲁棒性**：`_strip_code_fence` 用正则 `^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$`（大小写不敏感、跨行）剥离 Markdown 代码块；`_parse_loose_json` 容忍 JSON 周边的散文。
- **安全**：`MIMO_API_KEY` 仅从环境读取，绝不入源码、绝不打日志。未设时走启发式帧差（`judge_source="Heuristic-Fallback (No API Key)"`），报告仍产出但为非语义。

### 3.2 健壮的检查点下载器：`download_checkpoints_v2.py`

核心设计思想：**只追加，绝不覆盖**。
- 8MB 固定块 Range 请求。
- **仅 HTTP 206 才 append**；收到 200（服务器忽略 Range）则 `raise RuntimeError` 拒绝写入。
- 从 `dest.stat().st_size` 断点续传。
- CDN URL 过期（403）自动重新 resolve。
- 验证最终字节数 == HEAD 的 `Content-Length`。

### 3.3 闭环脚本：`run_stage1_eval.py`

镜像 `examples/closed_loop.py`，关键点：
- `WorldModelEnv(reward=mimo_client, compress_actions=True, keep_frames=True)` —— reward 挂载是 World Judge 的唯一入口。
- `head_frames = head_view_frames(env.frames)`（**在 `with` 块内捕获**，`env.close()` 后 `self._frames` 仍在，但块内更安全）。
- 报告用规范键 `judge_source`（非 `judge`）。

### 3.4 秘密管理

- `scripts/env.sh`：导出非敏感配置，**绝不** export `MIMO_API_KEY`。
- `scripts/secrets.env`（gitignored）：`MIMO_API_KEY`/`HF_TOKEN`/`GITHUB_TOKEN`，运行前 source。
- `.gitignore`：确认 `scripts/secrets.env` 被忽略（`git check-ignore` 验证）。
- **审计**：所有 commit 扫描，仅出现占位字符串 `"<your_key>"`（在一条 WARNING 消息里），无真实密钥泄露。

---

## 4. 最终评估结果（真实 MiMo 语义判分）

闭环推演共 **739.2 秒**，**27 次远程 MiMo 调用**（24 次 in-loop + 3 次事后 reasoning）。`verify_outputs.py` exit 0。

| Demo | 任务 | 状态 | 得分 | 闭环内 success 轨迹 | reasoning（MiMo 原话） |
|---|---|---|---|---|---|
| demo_000 | 右臂抓壶倒水入杯 | ✅ | **0.90** | `[0,0,0,0,1,1,1,1]`（step4 起 success=1.0） | "successfully picked up the kettle... poured the liquid into the cup" |
| demo_001 | 抓洗面奶放入篮 | ❌ | **0.00** | `[0,0,0,0,0,0,0,0]` | "grasped the bag of chips instead of the facial cleanser" |
| demo_002 | 左臂抓毛巾擦镜 | ❌ | **0.30** | `[0,0,0,0,0,0,0,0]` | "grasped the towel but did not perform... wiping" |

**判分器来源**：3 个 demo 全部为 `MiMo-mimo-v2.5 (World Judge)`（真实语义判分，非启发式回退）。

**判分质量观察**：
- demo_000 的 in-loop success 轨迹 `[0,0,0,0,1,1,1,1]` 极具说服力——前 4 步在抓取（未成功），step4 抓到壶后 success 跃升到 1.0 并保持，与"倒水成功"的语义完全吻合。
- demo_001 抓错物体（洗面奶 → 薯片袋），MiMo 精准识别了物体级别的错误。
- demo_002 抓对了毛巾但没擦，MiMo 区分了"抓取成功"与"任务完成"。

这证明远程 MiMo 作为 World Judge **确有真实语义判分能力**，而非随机打分。

---

## 5. 给后续执行者的复现指南与检查清单

### 5.1 前置环境（务必先确认）

```bash
# 1. 网络（中国机器必做）：配 TUNA pip 镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 磁盘：所有东西导到 /mnt
export HF_HOME=/mnt/robot/.cache/huggingface
export PIP_CACHE_DIR=/mnt/robot/.cache/pip
# conda envs_dirs 指向 /mnt/robot/conda/envs

# 3. 驱动/CUDA：只确认，不碰
nvidia-smi   # 应见 580.159.03
nvcc --version  # 系统 11.8，但项目用 torch wheel 自带 cu126，不动系统
```

### 5.2 复现步骤（按此顺序，跳坑最少）

1. `source scripts/env.sh`（env 配置）+ `source scripts/secrets.env`（密钥，自行准备 `MIMO_API_KEY`/`HF_TOKEN`/`GITHUB_TOKEN`）。
2. 建双 conda 环境（gesim py3.10 / openpi py3.11）。openpi 环境注意：lerobot 用 pinned git commit 0.1.0，`numpy<2`，`regex` 先于 torch 装。
3. 下检查点：**直接用 `scripts/download_checkpoints_v2.py`，别用 curl**。确保**无其他下载进程并发**（`ps aux | grep -E 'curl|download'` 应只有 v2 一个）。
4. 启服务：`python scripts/launch_services.py --timeout 600`。若 WM 报 ImportError，按坑 D 关 config flag。
5. MiMo 预检：`python scripts/test_mimo_api.py`。若报 "no JSON object" 且 content 为空 → 坑 C（`max_tokens` 调大到 2048）。
6. 闭环推演：`python scripts/run_stage1_eval.py --steps 8`。
7. 自检：`python scripts/verify_outputs.py`，应 exit 0。

### 5.3 检查清单（对照 Stage1_Plan 自检矩阵）

| 项 | 命令 | 通过标准 |
|---|---|---|
| 两个环境在 /mnt | `python -c 'import sys;print(sys.prefix)'` | 落在 `/mnt/robot/conda/envs/...` |
| torch + GPU | `python -c "import torch;print(torch.cuda.is_available(),torch.cuda.get_device_name(0))"` | True, A800 |
| openpi transformers | openpi 环境 `python -c "import transformers;print(transformers.__version__)"` | 4.53.2 |
| 检查点完整 | `du -sh gesim/checkpoints/*` + 两个 `model.safetensors` 存在 | WM 4265803768B，pi05 7473091320B |
| 服务就绪 | `python scripts/launch_services.py --check-only` | exit 0 |
| MiMo 预检 | `python scripts/test_mimo_api.py` | 打印真实 JSON，exit 0 |
| RewardClient 合规 | `python -c "from scripts.vlm_reward_client import MiMoRewardClient; from gesim.rewards.base import RewardClient; print(isinstance(MiMoRewardClient(), RewardClient))"` | True |
| MiMo 配置 | `python -c "from scripts.vlm_reward_client import MiMoRewardClient; c=MiMoRewardClient(); print(c.api_base, c.model_name)"` | `https://token-plan-cn.xiaomimimo.com/v1 mimo-v2.5` |
| 交付物 | `python scripts/verify_outputs.py` | exit 0 |

### 5.4 已知的可降级项（出问题别卡住）

- `sparge_attention` → 设 `false`（SpargeAttn 不在 PyPI，回退 SDPA）。
- `liger-kernel` → 装不上时把 `liger_norm`/`liger_layernorm` 设 `false`。
- `flash-attn` → 装不上时按 config 关对应 flag。
- `pin`(pinocchio) → `pip install -e . --no-deps` 跳过，源码从不 import 它。
- `MIMO_API_KEY` 未设 → 启发式回退，报告仍产出（非语义，`judge_source=Heuristic-Fallback`）。

---

## 6. 经验教训汇总（一图速览）

```
中国网络 ─────────► ①先配镜像(TUNA/hf-mirror)再下任何东西，别用国际CDN裸跑
                    ②curl -C - 在会302的镜像上会因CDN返200而截断→用显式Range+仅206才写
                    ③换下载脚本前先 ps 确认旧进程真死(kill bash-pid 不杀 python 子进程)

远程VLM ─────────► ④MiMo等带chain-of-thought的模型，max_tokens要按reasoning+answer总长设
                    ⑤"HTTP 200但content空"→第一时间怀疑token预算被前置内容吃光
                    ⑥网络类错误回退启发式、API逻辑错误返0，绝不让远程抖动中断闭环

GE-Sim-V2 内核 ──► ⑦sparge/liger/triton/flash-attn全可选，ImportError就关config flag，别卡装内核
                    ⑧SpargeAttn(spas_sage_attn)根本不在PyPI，必关

环境/依赖 ────────► ⑨openpi依赖极度版本敏感：transformers4.53.2/numpy<2/lerobot0.1.0(pinned commit)
                    ⑩regex要先于torch装(否则pip解析器报No matching distribution)
                    ⑪nested submodule浅克隆不可靠→直接clone --depth 1 + fetch --depth 1 <commit>

进程/源码核对 ───► ⑫后台服务用setsid隔离+按PID精确kill，别pkill整个进程组(会误杀当前shell, exit144)
                    ⑬执行二手计划前必实读源码核对API签名(env.step无done/RewardResult是dataclass/
                       head_view_frames取axis-2非axis-1/server无--model_path)
                    ⑭密钥仅从环境读，绝不入源码/secrets.env gitignored/commit前扫泄露
```

---

## 附录：关键文件索引（供 Agent 快速定位）

| 文件 | 作用 |
|---|---|
| `scripts/env.sh` | 环境导出（HF/pip 缓存导 /mnt，MiMo 配置；不含密钥） |
| `scripts/secrets.env` | 密钥（gitignored）：MIMO_API_KEY/HF_TOKEN/GITHUB_TOKEN |
| `scripts/vlm_reward_client.py` | **核心**：MiMoRewardClient，RewardClient Protocol 实现 |
| `scripts/test_mimo_api.py` | MiMo API 预检（4 帧假数据探活） |
| `scripts/download_checkpoints_v2.py` | 健壮的 chunked Range 下载器 |
| `scripts/launch_services.py` | 启动 WM+策略服务，就绪探测 |
| `scripts/run_stage1_eval.py` | 闭环推演主脚本（镜像 closed_loop.py） |
| `scripts/verify_outputs.py` | 交付物自检（exit 1=失败） |
| `run_stage1.sh` | 一键入口 |
| `gesim/configs/gesim_v2.yaml` | 配置（sparge_attention:false） |
| `outputs_stage1/stage1_eval_report.{json,md}` | 最终评估报告 |
| `.omc/handoffs/stage1-execution-status.md` | 执行状态快照 |

> **执行仓库**：`/mnt/GE-Sim-V2-tour`，分支 `feature-stage1`，提交 `a27943d → 42502da`（4 提交）+ 子模块 `d711620`。

---

*本纪要由执行该计划的 AI Agent（Claude Code）事后撰写，所有结论基于执行日志、git 历史与已落盘源码。坑 B（双下载器并发损坏）与坑 C（chain-of-thought 吃光 token）是全流程最耗时、最隐蔽的两个，后续执行者务必优先规避。*
