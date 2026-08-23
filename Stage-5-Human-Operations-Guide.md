# Stage 5 人类操作指导:RoboColiseum 线上评测查看进度与结果

> 适用范围:Stage 5(Stage 1 π0.5 基线接入 RoboColiseum 线上评测)。
> 评测在平台侧渲染与判分;本地只跑推理 agent(反向 WS 隧道)+ 本地策略服务。
> 本文所有命令都在 `/mnt/GE-Sim-V2-tour/` 下执行(除非另注明路径)。

---

## 0. 30 秒速查表

| 想看什么 | 命令 / 位置 |
|---|---|
| 两个 agent 活着吗、处理到第几帧 | `cat /home/vipuser/stage5_outputs/logs/agent_jobA*_status.json` |
| 平台侧任务进度(0/10 → 10/10) | `tail -5 /home/vipuser/stage5_outputs/logs/poll_jobA.log` |
| 最终成绩(分数/排名) | `/home/vipuser/stage5_outputs/stage5_robocoliseum_report.md` |
| 看机器人"看到"了什么(视频) | `/home/vipuser/stage5_outputs/obs_videos/<tag>/*.mp4` |
| 每个任务的得分明细 | `/home/vipuser/stage5_outputs/results/final_jobA.json` / `final_jobB.json` |
| 排行榜 | 见 §4.2(浏览器打开 robocoliseum.ai 或 curl) |

---

## 1. 评测过程中:查看进度

### 1.1 agent 实时状态(最直观)

每个 agent 每 10 帧更新一次状态文件(纯 JSON,随时可看):

```bash
cat /home/vipuser/stage5_outputs/logs/agent_jobA_status.json
# 关注字段:
#   agent_state     应为 RUNNING(WARMUP 说明刚连上;DRAINING 说明收尾)
#   frames_processed  已处理的观测帧数(持续增长 = 正常)
#   last_task       正在评测的任务名(如 pick_block_number)
#   last_infer_ms   最近一次推理耗时(数百 ms 正常)
#   last_event      infer=正常;policy-error-fallback/nan-fallback=推理出错已兜底
```

两个 agent(jobA/jobA2 是 job A 的两个并行 agent;jobB 同理)。用循环刷新:

```bash
watch -n 15 'for f in /home/vipuser/stage5_outputs/logs/agent_job*_status.json; do
  echo "== $f"; cat "$f" 2>/dev/null; echo; done'
```

### 1.2 agent 生命周期日志(详细)

```bash
tail -f /home/vipuser/stage5_outputs/logs/agent_jobA.log
# 关键行:
#   state -> WARMUP / state -> RUNNING   生命周期推进
#   session open: <uuid>                 平台分发了一个评测 case
#   first envelope: left_arm=50x7 ...    第一帧动作包络(形状自检)
#   frame 20 (task=xxx) infer_ms=350     每 20 帧一次心跳
#   session close: <uuid>                一个 case 结束
#   drain received, agent finished cleanly   job 全部 case 完成,agent 正常退出
```

### 1.3 平台侧进度(任务级)

轮询脚本每 30 秒把平台状态写进日志:

```bash
tail -f /home/vipuser/stage5_outputs/logs/poll_jobA.log
# state=evaluating progress=2/10   ← 已完成 2/10 个任务
```

或直接问平台(需登录,见 §4.1):

```bash
source ~/.simubotix-challenge.env   # 只在刚登录过时有效;过期就重跑 stage5_check_jobs.py
curl -sS "$BASE_URL/api/challenge/jobs?page=1&per_page=20" \
  -H "Authorization: Bearer $CHALLENGE_TOKEN" | python3 -m json.tool | less
# 看每个 job 的 detailed_status / progress / score
```

### 1.4 观测帧(机器人视角的静态画面)

agent 把收到的每一帧 JPEG 落盘(三相机:head + 双腕):

```bash
ls /home/vipuser/stage5_outputs/obs_frames/jobA/        # 每个评测 case 一个目录
ls /home/vipuser/stage5_outputs/obs_frames/jobA/<session>/ | head
#   step_000000_head.jpg / step_000000_hand_left.jpg / ...
#   meta.jsonl  ← 每帧的 prompt/任务名/关节状态/动作摘要
```

单帧可直接用图片查看器打开;连续观看用 §3 的拼接 MP4(评测结束后生成;
想中途生成也可以随时跑渲染脚本,不影响评测)。

### 1.5 本地策略服务健康

```bash
curl -sS http://127.0.0.1:8000/healthz    # OK = 策略服务正常
nvidia-smi                                # 显存 ~10G 正常
tail -5 /home/vipuser/stage5_outputs/logs/policy_server.log
```

### 1.6 判断"卡住了还是正常慢"

| 现象 | 判断 |
|---|---|
| frames_processed 不再增长、agent_state=RUNNING | 大概率正常:平台侧在仿真/判分,不发包(每帧间隔可达数十秒) |
| 日志出现 `tunnel error` 后 `reconnect in Xs` | 网络抖动,SDK 自动重连,**不要手动重启 agent** |
| 日志 30 秒内出现 `warmup failed` 或 agent 进程退出 | 异常,查 `agent_job*.log` 末尾的 traceback |
| 进度 0/10 超过 ~20 分钟且无 session open | 平台排队中,正常等待 |

---

## 2. 评测过程中:观察仿真情况

**本地看不到平台渲染画面**——仿真在 RoboColiseum 平台侧的 Isaac Sim 里跑,平台不回传视频。
本地能看到的"仿真情况"有三个来源:

1. **观测帧(推荐)**:§1.4 的 JPEG 流就是机器人摄像头看到的画面(平台渲染后发给
   agent 的)。逐帧翻看即可观察任务进行到什么程度(例如夹爪是否接近方块)。
2. **meta.jsonl**:每帧的 `state16`(关节位置)+ `action_first_row`(发出的第一个动作),
   可以用表格打开粗看轨迹是否平滑、是否原地不动:
   ```bash
   head -5 /home/vipuser/stage5_outputs/obs_frames/jobA/<session>/meta.jsonl | python3 -m json.tool
   ```
3. **官网(如果开放了 case 实时页)**:浏览器登录 robocoliseum.ai 查看 job 详情页。

---

## 3. 评测结束后:查看结果

### 3.1 总报告(先看这个)

```bash
cat /home/vipuser/stage5_outputs/stage5_robocoliseum_report.md
```

包含:每个 board(instruction/manip)的总分、每任务得分表、榜单上下文、
判分透明声明(跨任务域+跨机型基线测量,低分为预期)。

### 3.1.1 本次运行最终成绩(2026-08-22,已完成)

| board | 任务进度 | 总分 | 耗时 | 亮点/说明 |
|-------|---------|------|------|-----------|
| instruction (job 1140) | 10/10 completed | **0** | 16182s | 榜单第 19 名;榜单 top ~0.82,in-domain 基线 `pi05_instruction_baseline` 0.754,我们为零样本跨域 |
| manip (job 1141) | 10/10 completed | **0.0725** | 11043s | `g2op_manip_scoop_popcorn` 单任务 **0.725**(一次真实成功),其余 9 任务 0 |

两个 job 均 **0 次策略回退**、drain 干净退出;共 5442+3552 次真实推理,
录制 8994 张观测帧、渲染 20 个会话 MP4。`verify_stage5_outputs.py` 13/13 PASS。


### 3.2 每任务得分明细(原始 JSON)

```bash
python3 -m json.tool /home/vipuser/stage5_outputs/results/final_jobA.json | less
# tasks: { "<task_name>": {"score": [...], "total": ...}, ... }
```

### 3.3 观测视频(拼接 MP4)

评测结束后运行(一次性,几分钟):

```bash
source scripts/stage5_env.sh
python3 scripts/render_stage5_obs_videos.py --tag jobA     # 每个 case 一个 MP4
python3 scripts/render_stage5_obs_videos.py --tag jobB
```

输出 `/home/vipuser/stage5_outputs/obs_videos/<tag>/<session>.mp4`
(三相机并排:head 居左,双腕居右;**注意:这是推理侧收到的观测画面,
不是平台的完整仿真渲染**。)`index.json` 列出所有视频与帧数。

### 3.4 首帧状态核对记录

```bash
cat /home/vipuser/stage5_outputs/logs/first_obs_states.log
```

记录了每个 job 首帧的关节值/夹爪值/图像规格——用于核对 G2_omnipicker 与
g01op 训练分布的量纲差异(Stage 5 报告的"跨机型"声明的证据)。

### 3.5 交付物完整性自检

```bash
python3 scripts/verify_stage5_outputs.py    # exit 0 = 全部就绪
```

---

## 4. 浏览器/手动查询方式

### 4.1 重新登录拿 token(所有 API 查询的前提)

登录凭证(email/password)在 `/mnt/genesis-world-tour-docs/user_access_methods.txt`
(**不要**把密码贴到任何聊天/文档里)。刷新 token:

```bash
python3 scripts/stage5_check_jobs.py    # 自动登录并把 CHALLENGE_TOKEN 写入 ~/.simubotix-challenge.env(0600)
source ~/.simubotix-challenge.env
```

### 4.2 榜单与最佳成绩

```bash
# 本账号在某个 board 的最好成绩
curl -sS "$BASE_URL/api/challenge/best-score?board=instruction" \
  -H "Authorization: Bearer $CHALLENGE_TOKEN" | python3 -m json.tool
# 榜单(前 20)
curl -sS "$BASE_URL/api/challenge/leaderboard?board=instruction&page=1&per_page=20" \
  -H "Authorization: Bearer $CHALLENGE_TOKEN" | python3 -m json.tool | less
# 公开 top5
curl -sS "$BASE_URL/api/challenge/leaderboard/top5" | python3 -m json.tool
```

浏览器:打开 https://robocoliseum.ai → 登录(同一 email/password)→ Leaderboard 页。

### 4.3 查某个 job 的日志(失败诊断用)

```bash
source ~/.simubotix-challenge.env
curl -sS "$BASE_URL/api/challenge/job/<数字job id>/log" \
  -H "Authorization: Bearer $CHALLENGE_TOKEN" | python3 -m json.tool | less
# 数字 job id 见 results/job_check.json 的 jobs[].job_id(instruction=1140,manip=1141)
```

---

## 5. 安全红线(评测期间全程有效)

- `/mnt/genesis-world-tour-docs/user_access_methods.txt` 中的任何密钥/token/密码
  **不得**出现在终端回显、日志、报告、git 提交里。所有脚本只用变量引用。
- 凭证持久化只允许 `~/.simubotix-challenge.env`(权限 0600,自动维护)。
- kill agent 前先确认 job 已到终态(Finished/Failed/Cancelled)——评测中途 kill
  会丢在途 case;收到 `drain` 后 agent 会自行退出,不要 Ctrl-C 抢先。
