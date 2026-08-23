# Complete_Stage_5b — 用官方 π0.5 baseline 权重重跑 Stage 5（RoboColiseum）

> **定位**:本文档是 Stage 5(零样本跨本体评测,见 `Complete_Stage_5.md`)的姊妹篇。
> Stage 5 用我们自己的 Stage-1 checkpoint(`pi05_gesim_g01op_test`)跑出了 instruction 0 分 /
> manip 0.0725 分的"诚实零样本"结果;本文记录**换用官方提供的 π0.5 baseline 权重**在同一
> 两条赛道(instruction / manip)上的完整重跑——下载、环境、排坑、运行、结果与对比。
> 面向两类读者:想了解过程的人类,以及需要照着复现的 agent。
>
> **判分透明声明**: 所有分数来自平台侧 Isaac Sim 自动判分(我们无法也不干预);
> 本文所有结论以实测为准,不承诺结果。Stage 5b 不含本地 MiMo 判分(平台即判分方)。

---

## 0. TL;DR — 五条经验

1. **usage 页面是 JS SPA,curl 抓不到正文**。指导文字全在前端 bundle
   (`sim-challenge-frontend.ks3-cn-beijing.ksyuncs.com/static/UsageView-*.js`)里,
   以 JSON 数据结构内嵌,解包后才是人话。官方 π0/π0.5 baseline 推理仓库是
   `https://github.com/Anonymous-694/ACoT-VLA/tree/agibot_world_challenge`(与
   `challenge-baseline-model` SKILL 的 CONFIG 一致——SKILL 那段不是"debug 示例值")。
2. **ModelScope 权重匿名可下,不需要登录**。数据集 `agibot_world/GenieSim3.0-Dataset`
   的 `checkpoints/` 子目录公开;两个 board 权重各 ~12.4GB、共 ~24.9GB。登录方式
   备而未用。
3. **坑 S5-3(代理劫持)在官方 agent 上原样复发**。官方 `tunnel_agent.py` 的
   websockets 拨号没有 `proxy=None`(我们 Stage 5 的适配层有),环境里的
   `http_proxy=127.0.0.1:10900` 会把网关连接劫持到本地代理
   (报 `Connect call failed ('127.0.0.1', 10900)`),6 次重连几秒内烧完。
   修复:启动前 `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`。
4. **4 个 agent 同时冷启动会把宿主机内存打爆(OOM-kill)**。每个策略 restore 峰值
   ~11-12GB RSS(A800 机器宿主内存仅 47GB),4 个并发加载 → OOM killer 杀掉 1 个,
   且被杀的 agent 无任何报错日志(日志停在 "Restoring checkpoint")。修复:错峰启动
   (间隔 120s),或先起 3 个再补第 4 个。
5. **官方 agent 就是最好的适配层**。它内建了我们 Stage 5 手写的全部陷阱处理:T1
   plain-msgpack `.tolist()`、T2 warmup 空帧、相机改名、G2 21 维状态拼接、manip 的
   waist 维度输出。**不要自己重写适配层,直接用官方 `scripts/tunnel.sh`**。

---

## 1. usage 页面研究(任务起点)

`https://robocoliseum.ai/usage` 返回的 HTML 只有一个 `<script src="...bootstrap.js">`,
没有正文。抓取路径:

```
curl https://robocoliseum.ai/usage            -> 1916B 壳,无内容
  └─ bootstrap.js -> index-Bd8j9U-L.js        -> 引用 UsageView-BFU_vcES.js
       └─ UsageView-*.js                      -> 全部指导文字以 {type:"p",text:"..."}
                                               JSON 结构内嵌(中英双语)
```

解包(把 JS 字符串字面量逐段抽出)得到完整指南,与本任务相关的关键信息:

| 主题 | 官方指引 |
|------|----------|
| π0/π0.5 baseline 推理仓库 | `github.com/Anonymous-694/ACoT-VLA/tree/agibot_world_challenge` |
| baseline 权重下载 | HF `agibot-world/GenieSim3.0-Dataset/tree/main/checkpoints` 或 ModelScope `agibot_world/GenieSim3.0-Dataset/tree/master/checkpoints` |
| 启动方式 | `export CHALLENGE_TOKEN=<Token>`; `./scripts/tunnel.sh 0 <任务UUID> <隧道地址>` |
| 并发 | "在并发数上限(parallelism)内多启动数个服务" |
| 凭证安全 | "令牌、UUID、隧道地址均为敏感信息,请勿外泄" |
| 评测机制 | 平台出题+判分,本地推理服务反向拨号接入(与 Stage 5 实测一致) |

结合 `~/.claude/skills/challenge-baseline-model/SKILL.md`(本次任务里它终于派上用场,
Stage 5 时被判定"out of scope"):board ↔ checkpoint 映射
(instruction/robust → `instruction_and_robust_pi05`,manip → `manipulation_pi05`,
spatial → `spatial_pi05`),`tunnel.sh` 用 `PI05_BOARD` 选权重——**全部与官方仓库
`tunnel.sh` 实测一致,该 SKILL 在权重/仓库/VRAM 三个维度均无漂移**。

---

## 2. 环境与权重准备

### 2.1 官方推理仓库

Stage 5 排坑时已克隆过 `Anonymous-694/ACoT-VLA@agibot_world_challenge`
(位于 `/home/vipuser/stage5_outputs/acot_vla_src`,当时只为移植 TunnelClient);
本次直接复用,`git pull --ff-only` 确认最新。仓库自带:

- `scripts/tunnel.sh` — 官方启动入口(按 board 选 config+ckpt,算 XLA mem_fraction)
- `scripts/tunnel_agent.py` — 反向拨号 agent(状态机 + obs/action 适配)
- `src/openpi` + `packages/openpi-client` — openpi 工作区(uv workspace)
- `pyproject.toml` + `uv.lock` — 官方锁定的环境(jax 0.5.3 cuda12 / torch 2.7 / …)

### 2.2 uv 环境

机器无 uv;安装到用户目录(不碰系统、不进 conda):

```bash
UV_INSTALL_DIR=/home/vipuser/.local/bin curl -LsSf https://astral.sh/uv/install.sh | sh
cd /home/vipuser/stage5_outputs/acot_vla_src
UV_CACHE_DIR=/home/vipuser/.cache/uv uv sync        # ~25GB 缓存(与 .venv 硬链接,df 只计一次)
# 验证:uv run --no-sync python -c "import jax; jax.devices()"  -> [CudaDevice(id=0)]
```

### 2.3 ModelScope 权重下载

```bash
python3 -m venv /home/vipuser/modelscope_venv && ... pip install modelscope
modelscope download --dataset agibot_world/GenieSim3.0-Dataset \
  --include "checkpoints/instruction_and_robust_pi05/**" \
            "checkpoints/manipulation_pi05/**" \
  --local_dir /home/vipuser/stage5_outputs/acot_vla_src
```

- **匿名即可**,未用到 user_access_methods.txt 里的 ModelScope 登录(备而未用)。
- 注意 `--include "checkpoints/*"` 会匹配整个 checkpoints 树(936 文件,含 GR00T 等
  其它 baseline);必须精确到两个 board 子目录。
- 体量:instruction_and_robust_pi05 32 文件 12.44GB + manipulation_pi05 30 文件
  12.44GB(用 `HubApi().get_dataset_files(root_path=...)` 预先查得)。
- 下载完落位 `checkpoints/<name>/{params,assets,_CHECKPOINT_METADATA}`,
  其中 `assets/norm_stats.json` 正是 `create_trained_policy` 的读取路径
  (`load_norm_stats` 见 asset_id 含 `/` 时直接用 `ckpt/assets` 根)。
- `/mnt` 只剩 6.4G,**全部装在 /home/vipuser(40G+ 空闲)**。

### 2.4 本地冒烟测试(上线前必做)

每个 board 各加载一次官方 policy 并用随机 obs 跑一次 infer:

```
instruction: policy loaded in 21.3s; infer (50,16) 8.0s(首次编译) 
manip:       policy loaded in 13.4s; infer (30,16)   # horizon 30, manip 特有
```

manip 加载时有一条 `Could not load field indices from info.json ... /mnt/public/...`
WARNING——训练数据路径不存在,**无害**(`_adapt_obs` 注释明确:info.json 缺失 →
不做 remapping,期望外部已按训练布局拼好 21 维状态)。

---

## 3. 调试实录(按时间顺序)

**R1 · usage 页面抓不到内容。** `WebFetch`/`curl` 只拿到 "RoboColiseum" 标题壳。
根因:前端 SPA。修复:顺着 `bootstrap.js → index-*.js → UsageView-*.js` 把 JS bundle
里的 JSON 文本块解出来(§1)。

**R2 · uv 未装 + 缓存巨大。** `uv sync` 缓存 24G+(jax-cuda12 + torch + nvidia 全家桶)。
关键是 `UV_CACHE_DIR=/home/vipuser/.cache/uv`(默认会写 ~/.cache,同盘无妨但显式更稳),
且 uv 缓存与 `.venv` 硬链接共享数据块,df 不会双计。

**R3 · 官方 agent 拨号被本地代理劫持(坑 S5-3 复发)。** 4 个 agent 全部在 warmup
加载完 policy 后、正式拨号时炸:

```
tunnel error: [Errno 111] Connect call failed ('127.0.0.1', 10900)
隧道重连耗尽: giving up after 6 attempts
```

根因:环境里的 quickqservice 代理(127.0.0.1:10900,当时已挂)被 websockets 的
环境变量代理支持读到;我们 Stage 5 的适配层 `websockets.connect(..., proxy=None)`
绕开了它,官方 `tunnel_agent.py` 没有。修复:`stage5b_run_agents.sh` 里启动前
`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`
(agent 唯一的对外流量就是网关本身,清掉代理无副作用)。

**R4 · 4 个 agent 并发冷启动 → 宿主 OOM-kill。** 修复代理后重启 4 个 agent,
其中 jobD_1 的日志停在:

```
absl INFO Restoring checkpoint from .../manipulation_pi05/params.
```

之后再无输出、进程消失、无任何报错。查内核日志实锤:

```
kernel: Out of memory: Killed process 124466 (python3) ... anon-rss:11223168kB
```

根因:每个 jax 进程 restore checkpoint 时宿主内存峰值 ~11-12GB,4 个同时加载
撞穿 47GB 宿主内存。修复:错峰启动(其余 3 个已加载完毕、稳定在 ~8GB 后,单独补启
第 4 个,22.6s 加载成功)。`stage5b_run_agents.sh` 已加 120s 启动间隔。

**R5 · agent 拨号时间远晚于启动时间。** 重启后约 1.5h 日志里才出现
`dialing gateway`,一度误以为卡死。实为 `uv run` 并发锁 + 网关侧任务调度延迟的
叠加,无需干预,耐心等 `state -> WARMUP` 即可。

**R6 · CHALLENGE_TOKEN 过期。** Stage 5 存的 JWT 已失效(`{"error":"not login"}`),
重新用 access 文件里的 email/password 登录刷新(与 Stage 5 相同路径)。quota 实测
`{"limit":99,"remaining":99,"used":0}`——再次印证 **99 总量,不是 SKILL 说的 4/天**。

---

## 4. 坑目录(症状/根因/修复/验证)

### 坑 S5-13 · usage 页面是 SPA,curl/WebFetch 抓不到指导文字
- **症状**: `curl https://robocoliseum.ai/usage` 只有 1.9KB 壳,无任何指引。
- **根因**: 前端渲染,正文内嵌在 `UsageView-*.js` 的 JSON 数据结构里。
- **修复**: 抓 `bootstrap.js → index-*.js → UsageView-*.js`,解出 `{title,text,items,code}` 块。
- **验证**: 解出完整中英双语指南(§1 表格),且与 challenge-baseline-model SKILL 互相印证。

### 坑 S5-14 · ModelScope 下载必须精确 include,匿名可用
- **症状**: `--include "checkpoints/*"` 匹配 936 个文件(含全部其它 baseline)。
- **根因**: include 是通配;checkpoints/ 下还有 GR00T 等大目录。
- **修复**: 精确到 `checkpoints/<board_ckpt>/**`;匿名直下,无需登录。
- **验证**: `get_dataset_files(root_path=...)` 查得 32/30 文件、各 12.44GB;下载后
  `find ... -name "*.incomplete" | wc -l` = 0,`assets/norm_stats.json` 在位。

### 坑 S5-15 · 官方 agent 无 proxy=None,代理环境劫持拨号(坑 S5-3 复发)
- **症状**: `[Errno 111] Connect call failed ('127.0.0.1', 10900)`,6 次重连秒耗尽。
- **根因**: websockets 15 读 `http_proxy` 环境变量;官方 `tunnel_agent.py` 未禁用代理
  (我们自己的 stage5_adapter.py 当时写了 `proxy=None`,所以 Stage 5 没炸)。
- **修复**: 启动脚本里 unset 全部代理变量。
- **验证**: 重启后 4 个 agent 全部 `state -> RUNNING` 并开始推理。

### 坑 S5-16 · 4 agent 并发冷启动宿主 OOM-kill(无报错静默死)
- **症状**: 某 agent 日志停在 `Restoring checkpoint`,进程消失,无 Traceback。
- **根因**: jax restore 峰值 ~11-12GB RSS × 4 并发 > 47GB 宿主内存;内核 OOM killer
  直接 SIGKILL(应用层无法捕获)。
- **修复**: 错峰启动(120s 间隔);或先起 N-1 个、加载稳定后再补。
- **验证**: 补启的 agent 22.6s 加载成功(页缓存已热),4 agent 全部 RUNNING,
  GPU 27.4GB / 宿主空闲 26GB+。

### 坑 S5-17 · 网关侧停摆:同 agent_id 重连无效,须换新 agent_id 重启
- **症状**: case 进行中 agent 报 `keepalive ping timeout` 断开;自动重连后 TCP
  ESTABLISHED,但网关 20+ 分钟无 warmup、无数据帧,平台 progress 冻结。
- **根因**: 网关会话管理器卡死在已死 session 的句柄上;同 agent_id 重连不会触发
  重新派发。
- **修复**: 杀掉该 job 的全部 agent,以全新 agent_id 重启(错峰);网关随即重新
  warmup 并把 pending case 派发给新 agent。
- **验证**: 17:42 重启 -> 17:46 重新派发 -> 17:58 case 完成(0.81 分)-> 17:59 drain。

---

## 5. 运行与结果

### 5.1 运行过程

- 4 个官方 agent(每 board 2 个,`PI05_PARALLELISM=4` -> mem_fraction 0.22,
  A800 实测共 27.4GB VRAM,每 agent ~7GB),13:34-13:47 全部 RUNNING。
- 推理速度 **~85-100ms/inference**(Stage 5 我们自己的链路 ~350ms;官方 agent
  in-process 调用,无本地 WS 跳数)。
- 全程 **0 handler error、0 推理 fallback**(4 份 agent 日志 grep 验证)。
- jobD(manip)14:59 完成 9/10、15:09 终态;jobC(instruction)推进较慢,15:55
  到 9/10 后最后一个 case 出现网关侧停摆(见 §5.2),17:42 重启 agent 池,
  17:46 平台重新派发该 case,17:58 完成、17:59 全部 drain。

### 5.2 过程异常:instruction 最后一个 case 网关停摆(坑 S5-17)

第 10 个 case(`g2op_if_pick_block_size`)17:06 派发到 jobC_2,正常推理 20 分钟
后,**网关停止响应**(我们 agent 的 keepalive ping 10s 无 pong ->
`sent 1011 (internal error) keepalive ping timeout; no close frame received`,
agent 主动断开)。agent 按 0.5s 退避自动重连,TCP 层面连上,但网关此后
**20 多分钟一个字节未发**(无 warmup、无数据帧)——会话管理器卡死在已死
session 的句柄上,平台侧 progress 冻结在 9/10。

**修复:杀掉两个 C agent,以全新 agent_id 重启**(错峰)。17:42 新 agent 连上、
17:46 网关把 pending 的 case 重新派发给新 agent、17:58 完成、17:59 drain。
该 case 最终 0.81 分,与同板其它 case 同量级,无中断残留影响。

**教训**:网关侧停摆时,agent 的自动重连(同 agent_id)不足以恢复;**换新
agent_id 重启 agent 池**才能触发平台重新派发。判断依据:重连后 TCP ESTABLISHED
但日志长时间无 `state -> WARMUP` / 数据帧。

### 5.3 最终成绩(平台侧自动判分)

| board | job | 总分 | 任务数 | 耗时 |
|-------|-----|------|--------|------|
| instruction | 1145 (jobC) | **0.745** | 10/10 | 11875s (~3.3h) |
| manip | 1146 (jobD) | **0.604** | 10/10 | 7271s (~2.0h) |

instruction 逐任务(pick_block_color 0.91 最高,pick_block_shape 0.51 /
straighten_object 0.53 最低):
billiards_color 0.85 / block_color 0.91 / block_number 0.77 / block_shape 0.51 /
block_size 0.81 / common_sense 0.64 / follow_logic_or 0.80 / object_type 0.84 /
specific_object 0.80 / straighten_object 0.53。

manip 逐任务(open_door / pour_workpiece 0.95 最高;clean_the_desktop 0):
bimanual_hold_pot 0.73 / clean_the_desktop 0.00 / open_door 0.95 /
place_block_into_box 0.55 / pour_workpiece 0.95 / scoop_popcorn 0.93 /
sorting_packages 0.45 / sorting_packages_continuous 0.10 /
stock_and_straighten_shelf 0.58 / take_wrong_item_shelf 0.80。

---

## 6. 与 Stage 5 零样本跑的对比(同平台、同 board、不同权重)

| board | Stage 5(`pi05_gesim_g01op_test`,零样本跨域) | Stage 5b(官方 baseline,领域内) | 差值 |
|-------|---------------------------------------------|--------------------------------|------|
| instruction | 0.000 | **0.745** | +0.745 |
| manip | 0.0725 | **0.604** | +0.531 |

解读:

1. 官方 baseline 大幅领先,符合预期——它就是在这两条 board 的训练分布
   (GenieSim3.0 数据)上训练的,属**领域内上限**;我们的 checkpoint 是
   GE-Sim 2.0 里 kettle/facial-cleanser/towel 训的,属零样本跨域。
2. 这组对照**校准了 Stage 5 的结论**:0 分/0.0725 是跨域测量的真实结果,
   而非链路(隧道、协议、适配)问题——同一条链路换上官方权重即得 0.745/0.604。
3. 排名快照(查询时):instruction board 第 11 名,manip board 第 2 名
   (排行榜含各队提交;官方 baseline 与在榜强模型的差距见平台榜单)。
4. 单任务对照亮点:manip `scoop_popcorn` 我们零样本曾拿 0.725,官方
   baseline 0.925——零样本偶发的单任务成功与领域内水平仍有差距,但方向一致。

---

## 7. Agent 复现指南

前置:Stage 5 的 `~/.simubotix-challenge.env`(0600)、access 文件里的 RoboColiseum
email/password、A800(40G)+ 宿主内存 ≥47G、/home ≥ 30G 空闲。

```bash
# 1) 环境与权重(一次性,~2h)
cd /home/vipuser/stage5_outputs/acot_vla_src && git pull --ff-only
UV_CACHE_DIR=/home/vipuser/.cache/uv /home/vipuser/.local/bin/uv sync
modelscope download --dataset agibot_world/GenieSim3.0-Dataset \
  --include "checkpoints/instruction_and_robust_pi05/**" \
            "checkpoints/manipulation_pi05/**" --local_dir .
# 冒烟(每个 board 一次):create_trained_policy + 随机 obs infer

# 2) 提交两个 job(会各烧 1 个 quota;共 99)
python3 scripts/stage5b_submit_jobs.py          # jobC=instruction, jobD=manip

# 3) 起 agent(错峰!共 4 个:每 board 2 个)
bash scripts/stage5b_run_agents.sh C 2 4
bash scripts/stage5b_run_agents.sh D 2 4        # 脚本内部已带 120s 错峰

# 4) 轮询 + 报告(输出隔离在 stage5b/,不覆盖 Stage 5 报告)
OUT_STAGE5=/home/vipuser/stage5_outputs/stage5b python3 -u scripts/stage5_poll_result.py \
  --job-id <1145> --tag jobC --interval 60 &
OUT_STAGE5=/home/vipuser/stage5_outputs/stage5b python3 -u scripts/stage5_poll_result.py \
  --job-id <1146> --tag jobD --interval 60 &
# 终态后:
OUT_STAGE5=/home/vipuser/stage5_outputs/stage5b python3 scripts/generate_stage5_report.py \
  --tags jobC,jobD
OUT_STAGE5=/home/vipuser/stage5_outputs/stage5b python3 scripts/verify_stage5_outputs.py
```

上 agent 前检查清单:
- [ ] `nvidia-smi` GPU 空闲(4 服务共需 ~28G VRAM)
- [ ] `free -g` 宿主空闲 ≥ 25G(冷启动错峰后)
- [ ] `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`(坑 S5-15)
- [ ] 冒烟测试两个 board 的 policy 都能加载 + infer
- [ ] `~/.simubotix-challenge.env` 里 JOB_UUID/TOKEN/ENDPOINT_C、_D 四组齐全

故障分诊:

| 症状 | 诊断 | 处置 |
|------|------|------|
| `Connect call failed ('127.0.0.1', 10900)` | 代理劫持(坑 S5-15) | unset 代理变量后重启该 agent |
| 日志停在 `Restoring checkpoint` 且进程消失 | 宿主 OOM(坑 S5-16) | 单独补启该 agent |
| `not login` | JWT 过期 | 重跑 stage5b_submit_jobs.py(会刷新 token) |
| 日志长时间无 `dialing gateway` | uv 锁/网关调度延迟(坑 R5) | 等;>30min 再查进程 |
| `keepalive ping timeout` 后重连无事发生、progress 冻结 | 网关停摆(坑 S5-17) | 换新 agent_id 重启该 job 的 agent 池 |
| `handler error` | 单帧推理异常 | 看 Traceback;平台会重试,不中断整个 job |

---

## 8. 安全红线(与 Stage 5 相同)

- access 文件里的任何 key/email/password **永不**打印、入日志、入 git、入报告。
- 凭证只允许落在 `~/.simubotix-challenge.env`(chmod 0600;password 依旧不持久化)。
- ModelScope 登录信息备而未用(匿名可下);如未来需要登录,同样只进环境变量。
- 本文及报告中的 job uuid/token 一律打码。

---

## 9. 经验教训

| # | 教训 | 出处 |
|---|------|------|
| 1 | 官方 baseline 仓库 + tunnel.sh 是正解,自己重写适配层是负优化 | §0.5 |
| 2 | SPA 文档要抓 JS bundle | 坑 S5-13 |
| 3 | ModelScope include 必须精确;先查大小再下 | 坑 S5-14 |
| 4 | 代际交替的坑会复发:官方代码没做我们踩坑后加的防御(proxy=None) | 坑 S5-15 |
| 5 | 并发冷启动要错峰:OOM-kill 是静默的,唯一证据在 dmesg | 坑 S5-16 |
