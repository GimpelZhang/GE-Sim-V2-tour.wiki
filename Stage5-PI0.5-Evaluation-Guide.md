# Stage 5 完整执行纪要：Stage-1 π0.5 接入 RoboColiseum 线上评测

> **本文档定位**：这是对计划 `/mnt/GE-Sim-V2-tour-docs/Stage5_Plan_Detailed.md` 执行过程的**事后复盘纪要**，而非计划本身。重点记录**实际执行中踩的坑、调试实录、`~/.claude/skills/` 下 RoboColiseum SKILL 的参与情况（哪里帮了大忙、哪里与线上 API 不符需要现场纠正）**。它面向两类读者：(1) 想了解"到底发生了什么"的人；(2) 需要完成同样任务（把本地推理策略接入 RoboColiseum 线上评测）并避免重蹈覆辙的 Agent。所有结论均来自执行日志、git 历史（`feature-stage5` 分支 commit `0458aaa` -> `f3a119b` -> `f186a21`）与已落盘的源码/报告（`/mnt/GE-Sim-V2-tour/scripts/`、`/home/vipuser/stage5_outputs/`）。
>
> **执行环境**：NVIDIA A800-SXM4-40GB，Headless 云服务器（位于中国），驱动 580.159.03（禁改），系统 CUDA 11.8（禁破坏），`/mnt`（`/dev/vdb`）98% 满。开发仓库 `/mnt/GE-Sim-V2-tour`（分支 `feature-stage5`）。Stage 1/2/3/4 功能完全不受影响（Stage 5 仅做加法：11 个新脚本 + `run_stage5.sh`，未触碰任何已有文件）。
>
> **最终结果**：✅ 两个预创建 job board 各 10/10 episode 全部完成，**0 次策略回退**，全部干净 drain 退出，`verify_stage5_outputs.py` 13/13 PASS。**instruction (job 1140) 总分 0**（榜单第 19 名；榜单 top ~0.82，in-domain 基线 `pi05_instruction_baseline` 0.754，我们是零样本跨任务域+跨机型）；**manip (job 1141) 总分 0.0725**（`g2op_manip_scoop_popcorn` 单任务 0.725 = 一次真实成功）。共 8994 次真实推理（5442+3552），录制 8994 张观测帧、渲染 20 个会话 MP4。

---

## 目录

- [0. TL;DR - 一句话总结](#0-tldr---一句话总结)
- [1. 执行总览：架构与交付物](#1-执行总览架构与交付物)
- [2. SKILL 参与纪要（核心章节：SKILL 解决了什么、哪里错了怎么纠）](#2-skill-参与纪要核心章节skill-解决了什么哪里错了怎么纠)
- [3. 调试实录（真实报错序列，按时间线）](#3-调试实录真实报错序列按时间线)
- [4. 踩坑目录（症状 / 根因 / 修复 / 验证）](#4-踩坑目录症状--根因--修复--验证)
- [5. 关键设计决策](#5-关键设计决策)
- [6. 最终结果与诚实性审计](#6-最终结果与诚实性审计)
- [7. 给后续执行者的复现指南（Agent 照此执行）](#7-给后续执行者的复现指南agent-照此执行)
- [8. 故障分诊表](#8-故障分诊表)
- [9. 安全红线](#9-安全红线)
- [10. 经验教训汇总](#10-经验教训汇总)

---

## 0. TL;DR - 一句话总结

在不改 Stage 1-4 任何代码、推理 Agent 零 GPU 占用的前提下，把 Stage-1 的 π0.5 策略服务器（`pi05_gesim_g01op_test`，:8000）通过**反向 WebSocket 隧道**接入 RoboColiseum 线上评测，两个 board 跑满 10/10 episode、0 回退、干净 drain。最大的经验有五条：

1. **`~/.claude/skills/` 下的 challenge-* SKILL 是正确的起点，但不是权威**——wire 协议（观测/动作格式、plain-msgpack 陷阱、16-D 布局）完全按 SKILL 写一次通过；但 **HTTP API 层面（登录方法、job id 形态、配额、BASE_URL）与线上行为有多处不符**，全部靠 curl 实测纠正。教训：**SKILL 管"协议"，curl 管"API"**——凡是 4xx 语义拒绝，一律实测为准，不重试、不猜测。
2. **官方 SDK 未发布**——SKILL 推荐的 `./scripts/tunnel.sh` 与 `contestant_sdk/python/simubotix_agent.py` 都拿不到；TunnelClient 是从 ACoT-VLA 参考仓库（`scripts/tunnel_agent.py`，branch `agibot_world_challenge`）移植的等价实现。
3. **`no_proxy` 的方向与 Stage 2-4 相反**——Stage 2-4 里 `no_proxy="*"` 是保命的；Stage 5 里它会让隧道网关拨号失败，必须用精确的 `no_proxy="localhost,127.0.0.1,::1"`。同一个代理坑，两个 Stage 方向相反，极易踩错。
4. **三套 16-D 关节布局**（模型输入 grip-last / 策略服务器输出 WM 交错 / 平台包络切片基准 grip-last）是适配层最易错处，重排一行都不能错——但只要照 SKILL + 单测（`wm[j]=j` 模式断言）做，一次通过。
5. **0 分不等于流程坏了**——两个 job 都是 0 回退、动作非退化（std 达 0.27、关节位移 ~2 rad、夹爪有开合变化），0 分是**跨任务域+跨机型零样本迁移的真实测量**（G2 静息位形超出 g01op 训练分位范围、夹爪 -0.735 vs 训练 0..119.8）。在下结论"模型不行"之前，先排除"管道不通"。

---

## 1. 执行总览：架构与交付物

### 1.1 架构（一次推理调用的完整路径）

```
RoboColiseum 平台（Isaac Sim 渲染 + 自动判分，全在云端）
        │  反向 WebSocket 隧道（本机主动拨出，无需公网 IP）
        ▼
ws://120.92.88.78/api/challenge/tunnel?job=<uuid>&agent=<agent_id>
  Authorization: Bearer <job_token>
        │
        │  控制帧 = JSON 文本: warmup / session_open / session_close / drain
        │  数据帧 = 二进制 [uint32 BE sid_len][session_id][msgpack_numpy payload]
        ▼
本地推理 Agent ×2/job（scripts/stage5_adapter.py，零 GPU）
  解码 obs: JSON-RPC {"method":"infer","params":{images{head,hand_left,hand_right},
    states{arm_joint_states[14],gripper_states[2],waist_joint_states[5]},prompt,...}}
  JPEG -> RGB (cv2)，state16 = concat(arm[14], gripper[2])   ← grip-last 布局
        │  本地 WebSocket
        ▼
Stage-1 π0.5 策略服务器（:8000，~10G VRAM，两个 job 的 4 个 Agent 共享）
  返回 actions (H,16)  ← WM 交错布局 [L7,Lg,R7,Rg]
        │
        ▼  重排 WM交错 -> grip-last，按包络基准切片，全量 .tolist()
动作包络 {"result":{left_arm/right_arm{kind:"JOINT_ABS",values[[7]×H]},
  left/right_effector[[1]×H], waist(manip 才有)}}
  horizon: instruction=50, manip=30
```

### 1.2 交付物（全部落 `/home/vipuser/stage5_outputs/`，`/mnt` 98% 满）

| 文件 | 作用 |
|------|------|
| `scripts/stage5_env.sh` | Stage 5 环境（OUT_STAGE5、no_proxy 精确值、XLA prealloc off） |
| `scripts/stage5_adapter.py` | **核心**：TunnelClient + 观测/动作适配 + 录帧 + 兜底 |
| `scripts/stage5_policy_client.py` | :8000 策略客户端（锁 + 3 次重连） |
| `scripts/stage5_mock_test.py` | 6 项离线断言（不烧配额） |
| `scripts/stage5_check_jobs.py` | 登录 + job 清单 + uuid->数字 id + 凭据落盘 |
| `scripts/stage5_poll_result.py` | 轮询 /jobs + /result，终态快照 |
| `scripts/generate_stage5_report.py` | MD+JSON 报告 + 榜单 |
| `scripts/render_stage5_obs_videos.py` | 观测 JPEG -> 三相机并排 MP4 |
| `scripts/verify_stage5_outputs.py` | 交付物自检（13 项） |
| `run_stage5.sh` | 一键编排（线上评测门控在 STAGE5_RUN_ONLINE=1） |
| `results/final_job{A,B}.json` | 终态原始成绩 |
| `obs_frames/` 8994 帧 + `obs_videos/` 20 MP4 | 推理侧证据 |
| `logs/` | agent×4 / job / policy_server 日志 |

Git：`feature-stage5` 分支 3 个 commit，Author 全部为 `GimpelZhang <zjunchuan@gmail.com>`：
`0458aaa`（10 文件 1856 行新增）-> `f3a119b`（首帧日志修复）-> `f186a21`（报告 tag 修复 + CLAUDE.md Stage 5 章节）。

---

## 2. SKILL 参与纪要（核心章节：SKILL 解决了什么、哪里错了怎么纠）

`~/.claude/skills/` 下有 9 个 challenge-* SKILL（来自 RoboColiseum 平台方，随 genie_sim 仓库分发）。**它们全程参与了开发与调试**：计划阶段是需求来源，编码阶段是协议权威，调试阶段是分诊参考。但它们描述的是"设计中的平台"，实测线上 API 有 drifted。逐个交代：

### 2.1 参与度总表

| SKILL | 是否使用 | 用在哪个环节 | 结论 |
|-------|---------|-------------|------|
| `challenge-inference-protocol` | ✅ 重度 | 适配层编码（obs/动作 schema）、mock 测试断言设计 | **全程正确，价值最高** |
| `challenge-run-agent` | ✅ 重度 | 隧道契约、并发规则、drain 语义 | 契约正确；**推荐的两条启动路径都不存在** |
| `challenge-login` | ✅ | JWT 获取、`~/.simubotix-challenge.env` 0600 状态文件模式 | 模式正确；**BASE_URL 默认值与实际不符**（见 2.3） |
| `challenge-poll-result` | ✅ | 轮询脚本设计 | 端点正确；**响应键名/job id 形态有出入** |
| `challenge-ranking` | ✅ | 成绩报告的榜单上下文 | 全程正确（best-score 按 board 分域也对） |
| `challenge-troubleshoot` | ✅ | 登录/result 报错分诊 | **"4xx 是语义拒绝"启发式非常有用**；**配额数字错** |
| `challenge-help` | ⚪ 略读 | 总体了解 | 无冲突 |
| `challenge-submit-job` | ❌ 不用 | 用户明确：只测两个预创建 job，不提交新 job | 超范围 |
| `challenge-baseline-model` / `challenge-download-datasets` | ❌ 不用 | 不训新模型、不下数据集 | 超范围 |

### 2.2 SKILL 解决了什么问题（按贡献排序）

**(1) `challenge-inference-protocol`：适配层一次写对的头号功臣。**
它给出了完整的 wire 层契约，我们的适配层直接照抄结构、零协议层试错：

- **obs JSON-RPC 包络**：`images.{head,hand_left,hand_right}.{encoding:"JPEG",image_data:bytes,height,width}`（head 400×640，hands 1056×1280）、`states.{head_joint_states:[](G2 上 0 维),arm_joint_states:[14],waist_joint_states:[5],gripper_states:[2]}`、`prompt`、`task_name`、`episode_idx`、`episode_done`。
- **动作包络**：`left_arm/right_arm {kind:"JOINT_ABS",values:[[7]×H]}`、`left/right_effector [[1]×H]`、`waist`（manip 才有）。**切片基准 = grip-last**：`acts[:,0:7]=L, [7:14]=R, [14:15]=Lg, [15:16]=Rg, [16:]=waist`。horizon：instruction/spatial/robust=50，manip=30。
- **T1 陷阱（本次最值钱的一条）**：网关用**普通 msgpack**（不是 msgpack_numpy）解码 agent 响应——任何 numpy 数组都会变成 ext 乱码导致平台侧解析失败。=> 响应里所有数组必须 `.tolist()`。SKILL 明确指出了这一点，我们的 mock 测试第 5 项断言就是"用 `msgpack.unpackb(msgpack.packb(env))` 做 round-trip 且无 ext 类型"。
- 它还标注了**权威源码路径**（`main/source/geniesim/benchmark/policy/corobotpolicy.py` 的 `get_payload()/_parse_result()`）和**参考实现**（ACoT-VLA `scripts/tunnel_agent.py`）——后者正是我们 TunnelClient 的移植来源（见 2.3-3）。

**(2) `challenge-run-agent`：隧道生命周期与并发规则。**
- `agent_id` = 每进程一个 UUIDv4，嵌在 WS URL 查询串 `?job=<uuid>&agent=<id>`；认证走 `Authorization: Bearer`。
- ping 20s / timeout 10s / `max_size=None`；断线自动重连 ≤5 次、指数退避 0.5s->30s；**drain 之后绝不重连**（=> 我们把 drain 实现为 exit 0）。
- **并发规则**：每用户最多 `PARALLELISM` 个 agent 进程，超出者在 WS 升级后被立刻断开；每条隧道同一时刻只承载一个 session。=> 我们每 job 起 2 个 agent（共 4 个），共享一个策略服务器。

**(3) `challenge-troubleshoot`："4xx 从来不是网络抖动"启发式。**
登录和 /result 调试时（见 §3 Round 4/5），这条启发式阻止了两类错误动作：把 405/400 当网络抖动盲目重试（对 POST 端点会白白烧配额），以及把 500"invalid job_id"当平台故障等待。它的规则——**4xx = 语义拒绝，改请求再试；5xx 先查 token 再怀疑平台**——是 API 层调试的导航仪。它还给了"跨 shell 状态要 source `~/.simubotix-challenge.env`"的模式（AI 助手每条 Bash 都是新子 shell，export 不跨调用存活），我们全盘采纳。

**(4) `challenge-login` 的状态文件模式。**
`challenge_save_var` 函数（写 0600 的 `~/.simubotix-challenge.env` + 当场 export）被 `stage5_check_jobs.py` 采纳为凭据落盘方式，并按本项目安全规则**刻意不落密码**（只落 token/job 元数据）。

**(5) `challenge-ranking`：按 board 分域的榜单语义。**
best-score/rank/leaderboard 全部按 board（instruction/spatial/manip/robust）独立计，"没有全局总分"。报告里的榜单上下文（top ~0.82、in-domain 基线 0.754、我们 rank 19）直接来自这些端点，无需摸索。

### 2.3 SKILL 哪里与线上不符（现场纠正清单）

这是给后续 Agent 的**最重要的一节**——SKILL 文档与线上 API（2026-08 实测，`http://120.92.88.78`）的偏差全部记录在 `scripts/stage5_check_jobs.py` / `stage5_poll_result.py` 的实现里：

| # | SKILL 说法 | 线上实测 | 纠正方式 |
|---|-----------|---------|---------|
| 1 | 登录可走 GET+urlencode（早期版本描述） | **GET -> 405**；POST form -> 400；POST JSON 但 email 带空白 -> `user not found`；**POST JSON + email 去空白 -> 200** | `stage5_check_jobs.py` 用 `_request_json` POST JSON，email 先 `.strip()` |
| 2 | `BASE_URL` 默认 `https://robocoliseum.ai` | 实际网关在 `http://120.92.88.78`（预创建 job 的 tunnel 端点域名一致） | BASE_URL 固定为 120.92.88.78，tunnel 直连 `ws://120.92.88.78/api/challenge/tunnel` |
| 3 | 官方 SDK：`contestant_sdk/python/simubotix_agent.py` 或推理仓库 `./scripts/tunnel.sh` | **两条路径都不存在**（SDK 未发布，我们也没有官方推理仓库） | 从 ACoT-VLA（branch `agibot_world_challenge`）`scripts/tunnel_agent.py` 移植等价 TunnelClient，`websockets proxy=None` 直连 |
| 4 | 配额 **4 次/天** | **99 次总量**（`/quota` 返回 limit 99） | 按总量管理；但仍遵守用户"只测预创建 job"的约束，一次都没多烧 |
| 5 | `/api/challenge/job/<id>/result` 的 `<id>` | 必须是**数字 job id**（1140/1141）；传 uuid -> **500 "invalid job_id"** | 先 GET `/api/challenge/jobs`（键名是 **`items`**，不是 SKILL 示例里的其他名字），用 `items[].id` 做 uuid->数字映射 |
| 6 | 状态机 pending -> running 等 | 多一个 **`evaluating`**（agent 连上后进入）；终态 `completed`/`failed` | 轮询脚本的 ACTIVE 集合显式包含 `evaluating`（第一版漏了，见 §3 Round 8） |

**方法论结论**：SKILL 是**协议层的权威**（wire format、布局、生命周期——照它写一次通过），但**HTTP API 层以 curl 实测为准**（登录、id、键名、配额全 drift 了）。后续 Agent 的正确姿势：先读 SKILL 拿协议，再用两条只读命令（`/jobs`、`/current-user-info`）实测校准 API，之后才写代码。

---

## 3. 调试实录（真实报错序列，按时间线）

以下按真实发生顺序记录每一轮调试：症状 -> 定位 -> 修复 -> 验证。**线上评测期间（Round 7）一次报错都没有**——所有报错都发生在上线前的离线准备与上线后的收尾阶段，这正是 mock 测试-first 的回报。

### Round 0 - 网络探测：代理方向的"反向坑"

**症状**：Stage 2-4 的肌肉记忆是 `export no_proxy="*"`（quickqservice 代理会 503/挂死长调用）。第一反应照搬。
**定位**：读 Stage-5 架构——隧道网关 `120.92.88.78` 是**外网地址，且要用 websockets 直连**（`proxy=None`）；`no_proxy="*"` 虽不影响显式 `proxy=None` 的拨号，但一旦哪条 HTTP 走了 requests 默认链就会出问题；反之 localhost 的 :8000 调用又**必须**绕开代理。
**修复**：`stage5_env.sh` 里 `no_proxy="localhost,127.0.0.1,::1"`（精确值，不是 `*`），TunnelClient 拨号显式 `proxy=None`。
**验证**：curl 直连网关健康端点 + 本地 WS round-trip 均通。
**教训**：同一个代理，Stage 2-4 与 Stage 5 的正确配置**方向相反**——写 env 之前先想清楚"这次谁走代理、谁不走"。

### Round 1 - 策略服务器起不来：`ModuleNotFoundError: No module named 'openpi'`

**症状**：直接 `python gesim/openpi_serving/serve_pi05.py ...` 报 No module named openpi。
**根因**：`openpi` 只装在 openpi conda env 里，且 `serve_pi05.py` 依赖 `PYTHONPATH=gesim/openpi_serving` 下的伴生模块。
**修复**：用 `conda run --no-capture-output -n openpi env PYTHONPATH=/mnt/GE-Sim-V2-tour/gesim/openpi_serving ... bash scripts/serve_policy_pi05.sh` 启动（与 Stage 1 `launch_services.py` 同构）。
**验证**：WS round-trip 探活（策略服务器**没有 HTTP healthz**，只能打一次真 `reset()`），模型加载 30-60s。

### Round 2 - 找 SDK：官方 SDK 不存在 + genie_sim 克隆 LFS 失败

**症状**：按 `challenge-run-agent` SKILL 找 `contestant_sdk/python/simubotix_agent.py` -> 没有；浅克隆 genie_sim 时 LFS smudge 在 mesh 文件（.dae）上失败，checkout 中断。
**修复**：`GIT_LFS_SKIP_SMUDGE=1 git checkout HEAD -- .` 完成 checkout（mesh 与我们无关）；确认官方 SDK **未发布**后，从 ACoT-VLA（branch `agibot_world_challenge`）浅克隆并移植 `scripts/tunnel_agent.py` 里内联的 TunnelClient（该文件自注"equivalent to simubotix_agent.TunnelClient"）。
**验证**：写 `/home/vipuser/stage5_outputs/logs/sdk_notes.md` 固化 handler 签名（`on_frame(session_id, frame) -> bytes`）、msgpack 上下行变体、重连/drain 语义——这份笔记成为适配层的实现依据。

### Round 3 - mock 测试 dtype 断言过严

**症状**：本地 smoke 测试断言动作数组 float32，但策略服务器返回经 msgpack round-trip 后是 float64。
**修复**：mock 放宽为接受 float64（适配器内部统一 `astype(np.float32)`），其余断言不动。
**验证**：`stage5_mock_test.py` 6/6 PASS（含 plain-msgpack round-trip、`wm[j]=j` 重排正确性、空帧 warmup、包络形状、horizon 截断、no-op 兜底）。

### Round 4 - 登录三轮试错（405 -> 400 -> user not found -> 200)

**症状**：拿凭据调 `/api/challenge/login`，依次得到 405 / 400 / `{"status":"error","message":"user not found"}`。
**定位**：按 troubleshoot SKILL 的"4xx 是语义拒绝"启发式逐轮改请求而不是重试：405 = 方法错（GET 不行）-> 400 = 编码错（form 不行，要 JSON）-> user not found = **email 带了尾随空白**。
**修复**：`POST /api/challenge/login`，`Content-Type: application/json`，email 先 `.strip()`。
**验证**：`{"status":"ok","token":"<JWT>"}`。此后所有 API 带 `Authorization: Bearer`。

### Round 5 - `/result` 传 uuid 得 500 "invalid job_id"

**症状**：`/api/challenge/job/<uuid>/result` -> 500 `invalid job_id`。
**定位**：5xx 且报错体是明确语义 -> 不是平台故障（troubleshoot SKILL 的 5xx 分诊第二条：先怀疑自己）。猜到要**数字 id**，去 `/api/challenge/jobs` 里找——响应键是 `items`，`items[].id` = 1140/1141，`items[].job_uuid` 才是 uuid。
**修复**：`stage5_check_jobs.py` 做 uuid->数字 id 映射并落盘到 env 文件；poller/report 全用数字 id。
**验证**：`/job/1140/result` 返回 per-task 分数。

### Round 6 - 配额认知纠正

**症状**：SKILL/troubleshoot 反复强调"POST job 烧 1/4 日配额"，一度以为只剩很少次数。
**定位**：调 `/quota` 只读端点。
**修复**：确认 limit **99 总量**（非 4/天）。但我们仍遵守用户约束"只测两个预创建 job"，零额外消耗。

### Round 7 - 线上评测本体：一次报错都没有（值得记录）

Job A（instruction，2 agents）与 Job B（manip，2 agents）先后全流程运行：

```
jobA.log:  5 session open ... 2742 帧 ... drain received, agent finished cleanly
jobA2.log: 5 session open ... 2700 帧 ... drain received, agent finished cleanly
jobB1.log: 4 session open ... 1772 帧 ... drain received, agent finished cleanly
jobB2.log: 6 session open ... 1780 帧 ... drain received, agent finished cleanly
```

四个日志 `grep -cE "policy-error|nan-fallback|ERROR|Traceback"` 全部为 **0**；无一次断线重连；推理耗时稳定 ~350ms/帧。warmup 空帧、session 生命周期、包络格式全部第一次就与平台咬合——这是 Round 2/3 的 SDK 笔记 + 6 项 mock 断言的直接回报。

### Round 8 - 轮询脚本的两个小坑

**症状 A**：poller 后台运行但日志文件空。**根因**：Python stdout 块缓冲。**修复**：`python3 -u` 启动。
**症状 B**：job 明明在跑（agent 已连上）poller 却报"unknown/终态"。**根因**：平台状态机里 agent 连上后进入 **`evaluating`**，第一版 ACTIVE 集合只有 pending/running。**修复**：把 `evaluating` 加进 ACTIVE 集。

### Round 9 - 首帧日志打印 `[]`：`np.asarray(dict)` 的形状

**症状**：agent 首 obs 日志里 image_shapes 打成空 `[]`。
**根因**：对 dict 做 `np.asarray(...).shape` 得到 `()`，格式化后成空。
**修复**：改为记录 `image_specs`（每个相机的 `{height,width,jpeg_bytes}`）。commit `f3a119b`。
**验证**：重跑后首帧日志完整可读（这也是后来 R1/R2 跨机型测量的数据来源之一）。

### Round 10 - 报告 board 小节为空：tag 不匹配

**症状**：`generate_stage5_report.py` 生成的 MD 里两个 board 小节全空。
**根因**：脚本默认 `--tags "A,B"`，而 poller 落盘的是 `final_jobA.json` / `final_jobB.json`——`summarize_job("A")` 找 `final_A.json` 找不到。
**修复**：默认改 `--tags jobA,jobB`，展示名做 `job`/数字剥离。commit `f186a21`。
**验证**：重跑后 MD 含完整每任务得分表（instruction 10 任务全 0；manip scoop_popcorn 0.725）。
**教训**：跨脚本约定的文件命名（`final_<tag>.json`）要在两处用同一常量，或由 poller 导出 tag 清单给 report 消费。

### Round 11 - 0 分诚实性审计（不是修 bug，是排除"假 0"）

两个 board 出分后，在写结论前做了管道级审计，确认 0 分不是管道问题：

- **0 回退**：四个 agent 日志无一次 `policy-error-fallback` / `nan-fallback`（no-op 兜底从未触发）。
- **动作非退化**：动作 std 最高 ~0.27，关节指令有 ~2 rad 位移，夹爪指令有开合变化——不是输出常数。
- **帧数对账**：8994 帧 = 落盘 JPEG 数 = meta.jsonl 行数 = 各日志帧计数之和。
- **R1/R2 跨机型测量**（首帧日志 + meta.jsonl）：G2_omnipicker 臂关节为弧度制（单位相同）但**静息位形大部分落在 g01op 训练 q01-q99 分位范围之外**；夹爪 ~-0.735 vs 训练分布 0..119.8（分位归一化后直接削顶到 0）。=> 记录在案、**不做静默矫正**，分数反映诚实的跨域迁移能力。

---

## 4. 踩坑目录（症状 / 根因 / 修复 / 验证）

延续 Stage 3/4 的编号习惯，Stage 5 的坑以 `坑 S5-*` 编号（计划 §3.5 的 T1-T8 协议陷阱在实测中全部命中或确认）：

### 坑 S5-1（=计划 T1）：响应含 numpy 数组 -> 平台侧解析崩

- **症状**：agent 回帧后平台侧报解码错误/会话静默失败。
- **根因**：网关用**普通 msgpack**（raw=False）解码动作包络；numpy ndarray 会被编成 ext 类型。
- **修复**：包络里所有数组 `.tolist()`；打包用纯 Python 容器。
- **验证**：mock 第 5 项断言 `msgpack.unpackb(msgpack.packb(env))` round-trip 无 ext。线上 8994 帧零解码失败。

### 坑 S5-2（=计划 T2）：warmup 空帧

- **症状**：agent 一连上就抛异常/断线。
- **根因**：网关 control 帧 `warmup` 会让 client 以 `("", b"")` 调 handler——session_id 和 frame 都是空的。
- **修复**：handler 首行判定空帧直接返回 `b""`（我们的模型在 :8000 服务器里，无需加载）。
- **验证**：线上两次 warmup 均正常进入 RUNNING。

### 坑 S5-3：三套 16-D 关节布局

- **症状**：（若错，表现为手臂抖动/夹爪不动/左右臂互换——很隐蔽。）
- **根因**：同一个 16 维向量存在三种排列：模型输入 **grip-last** `[L7,R7,Lg,Rg]`；:8000 服务器输出 **WM 交错** `[L7,Lg,R7,Rg]`（与 Stage 1-4 相同）；平台包络**切片基准 grip-last**。
- **修复**：重排 `acts[:,0:7]=wm[:,0:7]; acts[:,7:14]=wm[:,8:15]; acts[:,14]=wm[:,7]; acts[:,15]=wm[:,15]`。
- **验证**：mock 用 `wm[j]=j` 模式逐位断言重排正确。

### 坑 S5-4：`no_proxy` 与 Stage 2-4 方向相反

见 §3 Round 0。`stage5_env.sh` 固化 `no_proxy="localhost,127.0.0.1,::1"`；TunnelClient 拨号显式 `proxy=None`。

### 坑 S5-5：SKILL 的 HTTP API 描述 drift（登录方法 / 数字 id / items 键 / 配额 / BASE_URL）

见 §2.3 对照表。全部以 curl 实测为准纠正，固化进 `stage5_check_jobs.py`。

### 坑 S5-6：官方 SDK 未发布

SKILL 的两条推荐启动路径（`tunnel.sh` / `simubotix_agent.py`）都不存在。从 ACoT-VLA 移植 TunnelClient。**后续 Agent 不要再花时间找官方 SDK，直接读 `scripts/stage5_adapter.py` 里的 TunnelClient。**

### 坑 S5-7：跨 shell 状态丢失（AI 助手每条 Bash 都是新子 shell）

`export` 不跨 Bash 调用存活。凭据/变量统一落 `~/.simubotix-challenge.env`（0600），每条命令开头 source。模式来自 challenge-login SKILL，对任何长流程多步骤任务通用。

### 坑 S5-8：后台 Python 日志"空文件"假象

块缓冲导致后台进程日志迟迟不落盘。诊断长流程一律 `python3 -u`。（Stage 3 也踩过同类。）

### 坑 S5-9：平台状态机多一个 `evaluating`

轮询脚本的"进行中"状态集合漏了它 -> 误判终态。已修。

### 坑 S5-10：策略服务器杀不干净（conda run 包装 pid）

pid 文件记录的是 `conda run` 包装进程，不是真正的 `serve_pi05.py` 子进程。收尾时用 `ps aux | grep serve_pi05 | grep -v grep` 找真实子 pid 杀，`nvidia-smi` 确认显存归零（4 MiB）。**与 Stage 3 坑 I 同源，复发一次。**

### 坑 S5-11：报告与轮询的文件名约定不一致

`final_<tag>.json` 的 tag 两处硬编码不一致 -> 报告小节全空。修为同源 tag。**约定：跨脚本文件名格式只定义一次。**

### 坑 S5-12：跨机型关节空间差异是"预期低分"的根因（不是 bug）

G2_omnipicker 静息位形超出 g01op 训练分位范围、夹爪量纲错位（-0.735 vs 0..119.8）。**记录不矫正**——报告判分透明声明明示。这是 Stage 5 的核心科学结论来源。

---

## 5. 关键设计决策

1. **Agent 零 GPU、策略集中**：4 个 agent 进程共享一个 :8000 策略服务器（~10G VRAM），agent 内只做编解码/重排/录帧。串行化用锁 + 3 次重连（`stage5_policy_client.py`）。 => 单卡即可跑满两个 job 的并行度。
2. **fail-safe 但绝不静默**：handler 任何异常 -> 回 no-op 包络（保持当前状态），绝不向上抛顶层 error（SKILL 明示：成功响应里出现顶层 `error` 会被 sim 视为 fatal）；同时状态 JSON 里记录 `policy-error-fallback`。**本次 0 次触发。**
3. **观测帧全量落盘**：每步每相机一张 JPEG + `meta.jsonl`（prompt/任务名/状态/动作摘要）。既满足用户"启用观测帧录制/MP4 拼接"的要求，又是事后"0 分诚实性审计"和 R1/R2 跨机型测量的数据底座。
4. **线上评测门控**：`run_stage5.sh` 的烧配额步骤藏在 `STAGE5_RUN_ONLINE=1` 之后，默认只跑离线部分（mock + 检查 + 报告）。防误触。
5. **报告透明声明（判分透明声明）**：明示判分全在平台侧（Isaac Sim 自动判分），我们的 obs 视频只是推理侧证据；跨任务域+跨机型定位写进报告头部。

---

## 6. 最终结果与诚实性审计

| Board | 进度 | 总分 | 耗时 | 备注 |
|-------|------|------|------|------|
| instruction (job 1140) | 10/10 completed | **0** | 16182s | 榜单 rank 19；top ~0.82；in-domain 基线 0.754 |
| manip (job 1141) | 10/10 completed | **0.0725** | 11043s | `g2op_manip_scoop_popcorn` **0.725**（一次真实成功），其余 9 任务 0 |

- 8994 帧真实推理（jobA 5442 + jobB 3552），~350ms/帧，0 回退，0 断线，4 个 agent 全部干净 drain。
- `verify_stage5_outputs.py` **13/13 PASS**（exit 0）；mock 6/6 PASS。
- 报告：`/home/vipuser/stage5_outputs/stage5_robocoliseum_report.md`（含判分透明声明 + 每任务得分表 + 榜单上下文）。
- 人类查看进度/结果的操作指导：`/mnt/GE-Sim-V2-tour-docs/Stage5_Human_Operations_Guide.md`。

**诚实结论**：Stage-1 的 `pi05_gesim_g01op_test`（水壶/洗面奶/毛巾演示训练）在 RoboColiseum 的 G2 机型上除一次 popcorn-scoop 外无法零样本迁移——与坑 S5-12 记录的跨机型关节空间差异一致。这是跨域基线的真实测量，不是管道缺陷（0 回退、动作非退化、平台侧自动判分）。

---

## 7. 给后续执行者的复现指南（Agent 照此执行）

前置：本机已有 Stage 1 策略 checkpoint（`gesim/checkpoints/pi05_gesim_g01op_test`）与 openpi conda env；凭据在 `/mnt/genesis-world-tour-docs/user_access_methods.txt`（**永不打印/入库**）。

```bash
# 1. 环境（注意 no_proxy 是精确值，不是 "*"）
source /mnt/GE-Sim-V2-tour/scripts/stage5_env.sh

# 2. 起策略服务器（conda run + PYTHONPATH；无 HTTP healthz，用 WS 探活，加载 30-60s）
/home/vipuser/miniconda3/bin/conda run --no-capture-output -n openpi \
  env PYTHONPATH=/mnt/GE-Sim-V2-tour/gesim/openpi_serving \
  bash /mnt/GE-Sim-V2-tour/gesim/openpi_serving/serve_policy_pi05.sh &   # :8000

# 3. 离线自检（不烧配额）——必须 6/6
python3 /mnt/GE-Sim-V2-tour/scripts/stage5_mock_test.py

# 4. 登录 + job 元数据（自动做 uuid->数字 id 映射、落盘 0600 env 文件）
python3 /mnt/GE-Sim-V2-tour/scripts/stage5_check_jobs.py

# 5. 每个 job 起 PARALLELISM 个 agent（每 job 2 个）+ 1 个轮询
python3 -u /mnt/GE-Sim-V2-tour/scripts/stage5_adapter.py \
  --job-uuid "$JOB_UUID_A" --access-token "$JOB_TOKEN_A" --tag jobA  &  # ×2（不同 agent_id 自动）
python3 -u /mnt/GE-Sim-V2-tour/scripts/stage5_poll_result.py --tag jobA &

# 6. 等待 drain（agent 自动 exit 0）——看进度：
#    cat /home/vipuser/stage5_outputs/<tag>/status.json   # agent_state / frames_processed / last_task
#    tail -f .../logs/agent_jobA.log                      # 每 20 帧心跳
# 7. 渲染观测视频 + 报告 + 自检
python3 /mnt/GE-Sim-V2-tour/scripts/render_stage5_obs_videos.py --tag jobA
python3 /mnt/GE-Sim-V2-tour/scripts/generate_stage5_report.py --tags jobA,jobB
python3 /mnt/GE-Sim-V2-tour/scripts/verify_stage5_outputs.py   # 必须 exit 0

# 8. 收尾：按真实进程名杀策略服务器（不是 pid 文件里的 conda run 包装），nvidia-smi 验显存归零
ps aux | grep serve_pi05 | grep -v grep    # kill <真实子pid>
```

检查清单（上线前逐条打勾）：

- [ ] mock 6/6（尤其 plain-msgpack round-trip 与 `wm[j]=j` 重排两项）
- [ ] `stage5_check_jobs.py` 拿到两个 job 的数字 id 与 token
- [ ] :8000 WS 探活通过
- [ ] `no_proxy` 是精确 localhost 值
- [ ] 磁盘：所有输出走 `/home/vipuser/stage5_outputs/`（/mnt 98% 满）
- [ ] 只测预创建 job，不 POST 新 job（配额 99 也不要烧）

## 8. 故障分诊表

| 症状 | 首查 | 常见根因 |
|------|------|---------|
| agent 一连上就断 | agent 日志 warmup 段 | warmup 空帧没短路（坑 S5-2） |
| 平台侧会话失败但 agent 无感 | 动作包络构造 | numpy 没 `.tolist()`（坑 S5-1） |
| 手臂乱动/夹爪不动 | meta.jsonl 动作摘要 | 16-D 布局重排错（坑 S5-3） |
| 登录 405/400/user not found | 请求方法与 email 空白 | 坑 S5-5 #1 |
| /result 500 invalid job_id | uuid vs 数字 id | 坑 S5-5 #5 |
| poller 说终态但 agent 还在跑 | 状态集合是否含 evaluating | 坑 S5-9 |
| agent 日志空 | 是否 `python3 -u` | 坑 S5-8 |
| 收尾显存不释放 | conda run 包装 pid | 坑 S5-10 |
| 分数 0 | 先做诚实性审计（§3 Round 11） | 可能是真的（坑 S5-12），也可能是管道问题——用回退计数/动作 std/帧数对账排除 |

## 9. 安全红线

- 凭据只存在两处：`/mnt/genesis-world-tour-docs/user_access_methods.txt`（源）与 `~/.simubotix-challenge.env`（0600；**刻意不落密码**）。任何密钥不得进入脚本/日志/报告/git/对话输出。
- `drain` -> exit 0，绝不重连；不手动 relaunch（会撞 SDK 的 30s 重连窗口）。
- 不 POST 新 job（用户约束：只测预创建的两个 board）。
- 代码里 `stage5_check_jobs.py` 只 `os.environ`/文件读键，永不打印键值。

## 10. 经验教训汇总

| # | 教训 | 通用化 |
|---|------|--------|
| 1 | SKILL 管协议，curl 管 API | 任何第三方文档：wire 层照写、HTTP 层实测校准后再写代码 |
| 2 | 官方 SDK 未发布 | 参考实现（ACoT-VLA）+ 一份固化笔记（sdk_notes.md）胜过找 SDK |
| 3 | 协议陷阱用单测钉死（`.tolist()`、重排、空帧） | 上线前 6/6 mock，线上才能 0 报错 |
| 4 | `no_proxy` 两个 Stage 方向相反 | 代理配置没有万能值，先画流量图 |
| 5 | 0 分先审计管道再下结论 | 回退计数 / 动作 std / 帧数对账 / 首帧状态日志，四件套排除假 0 |
| 6 | 跨脚本文件名约定单点定义 | `final_<tag>.json` 教训 |
| 7 | 杀 conda run 启动的服务要杀真实子进程 | Stage 3 坑 I 复发——值得写进肌肉记忆 |
| 8 | 跨机型量纲/分位差异记录不矫正 | 诚实测量优先于好看分数；透明声明写进报告 |
