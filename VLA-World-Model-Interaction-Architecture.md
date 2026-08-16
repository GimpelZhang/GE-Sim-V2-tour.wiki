# GE-Sim 2.0 闭环仿真中 VLA 模型与仿真环境的交互接口

> 代码层面调查文档：在本项目基于世界模型（world model）的 VLA 闭环仿真测试中，
> VLA 策略模型的**输入/输出如何与 GE-Sim 仿真环境产生交互**——包括接口形式、
> 接口调用、数据形状/类型、以及"图像如何传入 VLA、VLA 输出如何控制机器人本体"
> 的完整代码级链路。
>
> 仓库根目录：`/mnt/GE-Sim-V2-tour/`
> 子模块根目录：`/mnt/GE-Sim-V2-tour/gesim/`（AgiBot GE-Sim-V2 第三方子模块）
> 调查日期：2026-08-07
> 适用版本：Stage 1（3 demo × 8 step 闭环）及 Stage 3（46 episode 批量泛化评测）共用同一套接口。

---

## 目录

- [0. TL;DR 与核心结论](#0-tldr-与核心结论)
- [1. 闭环架构总览](#1-闭环架构总览)
- [2. 三个 16-D 布局（最容易踩坑的地方）](#2-三个-16-d-布局最容易踩坑的地方)
- [3. 接口 A：观测路径（仿真环境 → VLA）](#3-接口-a观测路径仿真环境--vla)
  - [3.1 EpisodeBundle → 首帧观测](#31-episodebundle--首帧观测)
  - [3.2 Observation 数据类](#32-observation-数据类)
  - [3.3 env.reset / env.step 如何构造下一个 Observation](#33-envreset--envstep-如何构造下一个-observation)
  - [3.4 OpenPIPolicy.infer：把 Observation 打包成策略服务器 payload](#34-openpipolicyinfer把-observation-打包成策略服务器-payload)
  - [3.5 WS :8000 传输：msgpack-numpy 二进制](#35-ws-8000-传输msgpack-numpy-二进制)
  - [3.6 策略服务器侧：π0.5 的输入预处理](#36-策略服务器侧π05-的输入预处理)
- [4. 接口 B：动作路径（VLA → 仿真环境）](#4-接口-b动作路径vla--仿真环境)
  - [4.1 策略输出：(horizon, 16) 动作块](#41-策略输出horizon-16-动作块)
  - [4.2 compress_action_chunk：50 → 25 的压缩](#42-compress_action_chunk50--25-的压缩)
  - [4.3 WorldModelEnv.step：分块循环与状态回传](#43-worldmodelenvstep分块循环与状态回传)
  - [4.4 PolicyBandRenderer：FK 轨迹带渲染（控制机器人本体的核心）](#44-policybandrendererfk-轨迹带渲染控制机器人本体的核心)
  - [4.5 关键澄清：没有物理仿真，世界模型是视频扩散](#45-关键澄清没有物理仿真世界模型是视频扩散)
- [5. 接口 C：世界模型服务端路径（:9000 仿真环境）](#5-接口-c世界模型服务端路径9000-仿真环境)
  - [5.1 WorldModelClient HTTP 接口](#51-worldmodelclient-http-接口)
  - [5.2 编解码：瓦片 JPEG + 原始字节（无 base64）](#52-编解码瓦片-jpeg--原始字节无-base64)
  - [5.3 服务端 app.py：stdlib http.server](#53-服务端-apppystdlib-httpserver)
  - [5.4 会话管理：Session 只存 3 个字段](#54-会话管理session-只存-3-个字段)
  - [5.5 帧生成与状态返回：25 帧 × 4 去噪步](#55-帧生成与状态返回25-帧--4-去噪步)
  - [5.6 奖励/裁判回环闭合](#56-奖励裁判回环闭合)
  - [5.7 服务端启动与健康检查](#57-服务端启动与健康检查)
- [6. 完整数据流图](#6-完整数据流图)
- [7. 接口契约速查表](#7-接口契约速查表)
- [8. 常见疑问解答](#8-常见疑问解答)

---

## 0. TL;DR 与核心结论

1. **闭环里有三个独立进程**，通过两类网络协议通信：
   - **世界模型服务器（WM :9000）** —— `gesim` 环，`python -m gesim.server`，HTTP（stdlib `http.server`）。**它本身就是"仿真环境"**。
   - **策略服务器（policy :8000）** —— `openpi` 环，π0.5 VLA，WebSocket（`websockets` 库）。
   - **闭环驱动进程** —— `run_stage1_eval.py` / `run_stage3_batch_eval.py`，构造 `WorldModelEnv` + `OpenPIPolicy`，串起两者。

2. **图像如何传入 VLA**：WM 每步生成 `(T,3,V,H,W)` float32 `[0,1]` 多视角帧 → 取**最后一帧** → `frame_to_view_images()` 拆成 3 个 `(H,W,3)` uint8 RGB 视角 → 装进 `Observation{images, state, task}` → `build_openpi_payload()` 展平成 `{observation.images.head/hand_left/hand_right, observation.state, prompt}` → **msgpack-numpy 二进制**经 WebSocket 发给 :8000 → 服务端把每张图 **aspect-squash resize 到 224×224**、状态 16→32 填零、分位数归一化 → 喂给 π0.5。

3. **VLA 输出如何控制机器人**：π0.5 返回 `(50,16)` 动作 → `compress_action_chunk` 压到 `(25,16)` → `PolicyBandRenderer.render()` 用**前向运动学（FK，编译的 `_g01_fk.so`）**把 16-D 关节角转成左右末端执行器（EEF）位姿 → 投影到每个相机视角画成**可视轨迹带** `(3,V,25,H,W)` + 每帧 `c2w` 相机位姿 → 上传给 WM。WM 把"轨迹带(3 通道) + 光线图(6 通道)"作为**条件信号**拼到视频扩散模型上，**生成机器人按轨迹带运动的新帧**。
   - **关键澄清：没有刚体物理仿真。** "机器人本体模型"不是物理引擎里的刚体，而是视频世界模型学着渲染与轨迹带一致的运动。动作不经过任何力/接触/积分求解。

4. **最容易踩的坑**：闭环里存在**三个 16-D 布局**，在不同边界被重排：
   - 模型内部：`[L7(0-6), R7(7-13), L_grip(14), R_grip(15)]`
   - WM 动作/状态（gesim 约定，`env.step` 消费）：`[L7(0-6), L_grip(7), R7(8-14), R_grip(15)]`
   - 策略输入状态（`obs.state`）：`[L7(0-6), R7(7-13), L_grip(14), R_grip(15)]`
   - 由 `GesimOutputs`（服务端）和 `wm_state_to_policy_state`（客户端）在边界处重排。

---

## 1. 闭环架构总览

```
EpisodeBundle.load(demo) ──► WorldModelEnv(reward=MiMoRewardClient)
        reset(bundle, conditioning="action")
            │
            ▼  (每个 step，Stage 1: ×8/demo)
   OpenPIPolicy.infer(obs)  ──► actions (50,16)  [WS :8000, π0.5]
            │   compress_actions=True  ──► 压到 (25,16)（非逐帧）
            ▼
   env.step(actions)
      ├─► PolicyBandRenderer.render(chunk) ──► FK 轨迹带 (3,V,25,H,W) + c2w
      ├─► WorldModelClient.set_episode_traj(band, c2w)  ──► /set_episode_traj  [HTTP :9000]
      ├─► WorldModelClient.step(chunk)      ──► /step  ──► 25 帧  [GE-Sim 2B, 4 去噪步]
      │       └─► 返回 frames (T,3,V,H,W) + state (T,16)
      ├─► last frame = next obs（frame_to_view_images）
      └─► MiMoRewardClient.evaluate(head_view_frames(frames), task) ──► RewardResult  [远程 VLM, 环内]
            │
   save_video(...mp4, fps=16)
   MiMoRewardClient.evaluate_with_reasoning(...)  ──► reasoning + final score（rollout 后）
```

**三个数据契约对象**（定义在 `gesim/src/gesim/types.py`，是 env/policy/reward 之间的共享合同）：

| 对象 | 字段 | 说明 |
|---|---|---|
| `Observation` | `images: dict[str,ndarray]`, `state: ndarray`, `task: str` | 单步多相机观测；env↔policy↔reward 共用 |
| `StepInfo` | `frames: ndarray`, `progress: ndarray\|None` | `env.step` 的额外输出 |
| `RewardResult` | `success: ndarray`, `progress: ndarray` | reward client 返回，均为 `(T,)` float32 |

---

## 2. 三个 16-D 布局（最容易踩坑的地方）

整条链路里，16-D 向量有**三种索引顺序**。`types.py:1-8` 的模块 docstring 是权威定义：

```python
# gesim/src/gesim/types.py:1-8
"""...
- World-model action/state layout (16-D): [L7_arm, L_grip, R7_arm, R_grip].
- Policy input state layout (16-D):       [L7_arm, R7_arm, L_grip, R_grip].
"""
```

加上策略服务器侧 `pi05_gesim.py:18-20` 定义的第 3 种（模型内部）：

| 布局名 | 索引 0-6 | 7 | 8-14 | 15 | 出现位置 |
|---|---|---|---|---|---|
| **模型内部** `[L7, R7, Lg, Rg]` | L7_arm | R7_arm(开始) | R7_arm(续)+L_grip | R_grip | π0.5 模型输出（32-D 填充的前 16 维） |
| **WM 动作/状态** `[L7, Lg, R7, Rg]` | L7_arm | L_grip | R7_arm | R_grip | `env.step` 的 `actions`、WM `/step` 返回的 `state`、FK 输入 |
| **策略输入状态** `[L7, R7, Lg, Rg]` | L7_arm | R7_arm(开始) | R7_arm(续) | L_grip... → 实为 R7 占 7-13、Lg=14、Rg=15 | `Observation.state`、发给 :8000 的 `observation.state` |

> 注：head（2 关节）+ waist（2 关节）= 4 维**不在** 16-D 向量里，单独存在 `state_joints` 的第 16:20 列，闭环中保持恒定（`policy_band.py:70` `_HEAD_WAIST_SLICE = slice(16,20)`）。

**两个重排函数在边界处转换**：

```python
# gesim/src/gesim/types.py:72-82 —— WM 状态 → 策略状态（env.step 末尾调用）
def wm_state_to_policy_state(state: np.ndarray) -> np.ndarray:
    """Reorder WM [L7, Lg, R7, Rg] -> policy [L7, R7, Lg, Rg]."""
    v = np.asarray(state, dtype=np.float32).reshape(-1)
    out = np.empty(STATE_DIM, dtype=np.float32)
    out[0:7] = v[0:7]      # L arm
    out[7:14] = v[8:15]    # R arm
    out[14] = v[7]         # L gripper
    out[15] = v[15]        # R gripper
    return out
```

```python
# gesim/openpi_serving/pi05_gesim.py:103-110 —— 模型输出 → WM 布局（服务端， GesimOutputs）
def __call__(self, data: dict) -> dict:
    actions = np.asarray(data["actions"])[:, :REAL_DIM]  # (horizon,16) 模型内部 [L7,R7,Lg,Rg]
    out = np.empty_like(actions)
    out[:, 0:7] = actions[:, 0:7]     # L arm
    out[:, 7] = actions[:, 14]        # L gripper
    out[:, 8:15] = actions[:, 7:14]   # R arm
    out[:, 15] = actions[:, 15]       # R gripper
    return {"actions": out}           # WM 布局 [L7,Lg,R7,Rg]
```

**常量锚点**：`STATE_DIM = ACTION_DIM = 16`（`types.py:18-19`）；`WM_GRIPPER_DIMS = (7, 15)`（`action_chunk.py:17-18`）——确认 WM 布局里夹爪在 7 和 15。`POSE_DIM = 16`（`model.py:122`）。

---

## 3. 接口 A：观测路径（仿真环境 → VLA）

### 3.1 EpisodeBundle → 首帧观测

**文件**：`gesim/src/gesim/episode.py`

`EpisodeBundle`（line 129）是冻结 dataclass，代表一个 episode 目录。关键字段（line 133-143）：

```python
intrinsic: np.ndarray          # (V, 3, 3)
extrinsic: np.ndarray          # (V, T, 4, 4)
first_frame: np.ndarray        # (3, V, H, W) float32 [0,1]
initial_state: np.ndarray      # (16,) float32, 策略布局 [L7,R7,Lg,Rg]
head_waist: np.ndarray | None  # (4,) [head_yaw, head_pitch, body_pitch, lift_body]
state_joints: np.ndarray | None   # (T, 20)
...
```

`first_frame` 在 `load()`（line 161-165）里由三张相机 PNG（`cur_head.png`/`cur_left.png`/`cur_right.png`，`_CAMERA_STEMS` line 26）拼成：每张经 `_load_camera_image`（line 70-122，`PIL.Image.convert("RGB")`）→ `_canonical_one_camera_to_chw` → `_chw_to_float01`（line 30-51，uint8÷255 / float÷255 / `[-1,1]→(x+1)/2`）→ `np.stack(chw, axis=1)` 得 `(3, V, H, W)`。

**轴语义**：axis0=RGB(3)，axis1=视角(V=3: head/left/right)，axis2-3=H,W。范围 `[0,1]` float32。

`initial_state`（line 167-178）：取自 `state_joints_0.npy[0, :16]`，若无则 `zeros(16)`。策略布局。

`first_observation()`（line 199-204）：

```python
def first_observation(self, task: str | None = None) -> Observation:
    return Observation(
        images=frame_to_view_images(self.first_frame),
        state=self.initial_state.copy(),
        task=task or self.task,
    )
```

> **注**：`head_waist` **不**进 `Observation`，只 `initial_state[:16]` 进。`head_waist` 另由 `PolicyBandRenderer` 使用。

### 3.2 Observation 数据类

**文件**：`gesim/src/gesim/types.py:22-35`

```python
@dataclass(frozen=True)
class Observation:
    """A single multi-camera observation, the contract between env, policies and rewards."""
    images: dict[str, np.ndarray]   # 键为 VIEW_NAMES; 值 (H,W,3) uint8 RGB
    state: np.ndarray               # (16,) float32, 策略布局 [L7,R7,Lg,Rg]
    task: str                       # 自然语言任务指令
```

- `images` 键：`VIEW_NAMES = ("head", "left_wrist", "right_wrist")`（line 16）；每值 `(H,W,3)` uint8 RGB。H,W 不由类型固定：Stage 1 demo 为 384×512（env docstring "3x384x512"），Stage 3 R2E2R 为 294×518。
- `state`：`(16,)` float32，策略布局。
- `task`：自然语言指令字符串。
- 冻结（`frozen=True`），被 `env.py`、`policies/base.py`、`policies/openpi.py` 共同 import。

### 3.3 env.reset / env.step 如何构造下一个 Observation

**文件**：`gesim/src/gesim/env.py`

`reset()`（line 73-112）末尾返回 bundle 首帧观测：

```python
# env.py:111-112
self._obs = bundle.first_observation(self._task)
return self._obs
```

reset 中先把 `first_frame` 上传 WM：`self._client.set_episode_data(bundle.first_frame)`（line 102），设相机参数（line 101）、设任务（line 100）、`client.reset()`（line 99）。`conditioning="action"`（闭环默认）时构造 `PolicyBandRenderer(bundle)`（line 109）。

`step()`（line 114-179）末尾用**最后生成帧**构造下一个 Observation：

```python
# env.py:171-178
next_state = (
    wm_state_to_policy_state(state[-1])              # WM 状态最后一行 → 策略布局
    if state is not None and state.shape[-1] >= ACTION_DIM
    else wm_state_to_policy_state(actions[-1])       # 退化：用最后一条动作
)
self._obs = Observation(
    images=frame_to_view_images(frames[-1]),         # 最后帧 → 3 视角 uint8
    state=next_state, task=self._task,
)
return self._obs, reward, state, StepInfo(frames=frames, progress=progress)
```

`frames` 是本步所有生成帧的拼接，`(T, 3, V, H, W)` float32 `[0,1]`（来自 `WorldModelClient.step`，`transport.py:107-146`）。`frames[-1]` 是最后一帧 `(3,V,H,W)`。

**`frame_to_view_images()`**（`types.py:51-60`）：把一个 `(3,V,H,W)` float `[0,1]` 帧拆成 per-view uint8 HWC：

```python
def frame_to_view_images(frame: np.ndarray) -> dict[str, np.ndarray]:
    frame = np.asarray(frame, dtype=np.float32)
    ...
    images: dict[str, np.ndarray] = {}
    for idx, name in enumerate(VIEW_NAMES):
        view = np.clip(frame[:, idx], 0.0, 1.0)
        images[name] = (view * 255.0).round().astype(np.uint8).transpose(1, 2, 0)
    return images
```

每视角输出 `(H, W, 3)` uint8，0-255，RGB（CHW 经 `.transpose(1,2,0)` → HWC）。

**所以"图像如何传入 VLA"的答案**：WM 生成的最后一帧 → `frame_to_view_images` 拆成 3 个 uint8 HWC 视角 → 进 `Observation.images`。

### 3.4 OpenPIPolicy.infer：把 Observation 打包成策略服务器 payload

**文件**：`gesim/src/gesim/policies/openpi.py`

payload 由**模块级函数** `build_openpi_payload`（line 27-50）构造，不是类方法。默认键映射（line 18-24）：

```python
DEFAULT_IMAGE_KEYS = {
    "head": "observation.images.head",
    "left_wrist": "observation.images.hand_left",
    "right_wrist": "observation.images.hand_right",
}
DEFAULT_STATE_KEY = "observation.state"
DEFAULT_PROMPT_KEY = "prompt"
```

```python
# openpi.py:42-50
def build_openpi_payload(obs, *, image_keys=None, state_key=DEFAULT_STATE_KEY,
                         prompt_key=DEFAULT_PROMPT_KEY) -> dict[str, Any]:
    image_keys = image_keys or DEFAULT_IMAGE_KEYS
    payload: dict[str, Any] = {
        state_key: np.asarray(obs.state, dtype=np.float32).reshape(-1),  # (16,) float32 策略布局
        prompt_key: obs.task,                                             # str
    }
    for view, key in image_keys.items():
        if view not in obs.images:
            raise KeyError(...)
        payload[key] = np.ascontiguousarray(obs.images[view])            # (H,W,3) uint8
    return payload
```

**payload 是扁平 dict**（点分键）：
- `"observation.state"`: `(16,)` float32，策略布局 `[L7,R7,Lg,Rg]`，原样转发。
- `"prompt"`: `str`（任务指令）。
- `"observation.images.head"` / `.hand_left` / `.hand_right`: `(H,W,3)` uint8 RGB，`ascontiguousarray`。

**图像此时是原始 uint8 HWC numpy 数组——没有 base64/JPEG 编码**。编码发生在 websocket 传输层（见 3.5）。

`infer()` 全文（line 95-114）：

```python
def infer(self, obs: Observation) -> np.ndarray:
    """Return an action chunk (horizon, 16) float32 in WM layout [L7, L_grip, R7, R_grip]."""
    payload = build_openpi_payload(obs, image_keys=self._image_keys,
                                   state_key=self._state_key, prompt_key=self._prompt_key)
    result = self._client.infer(payload)
    if "actions" not in result:
        raise KeyError(...)
    actions = validate_actions(result["actions"])
    if self._action_horizon is not None:
        actions = actions[: self._action_horizon]
    return actions
```

`__init__`（line 70-90）构造 `WebsocketClientPolicy(host=url)`（line 86）。`launch_services` 传的 `url` 是 `ws://localhost:8000` 形式，被当作完整 URI（见 3.5）。

### 3.5 WS :8000 传输：msgpack-numpy 二进制

**客户端文件**：`gesim/third_party/openpi/packages/openpi-client/src/openpi_client/websocket_client_policy.py`

传输是 **msgpack + numpy 扩展（不是 JSON，不是裸二进制）**：

```python
# websocket_client_policy.py:18-27
def __init__(self, host="0.0.0.0", port=None, api_key=None):
    if host.startswith("ws"):
        self._uri = host
    else:
        self._uri = f"ws://{host}"
    if port is not None:
        self._uri += f":{port}"
    self._packer = msgpack_numpy.Packer()
    ...
    self._ws, self._server_metadata = self._wait_for_server()   # 连上后先收一条 metadata
```

```python
# websocket_client_policy.py:47-54
@override
def infer(self, obs: Dict) -> Dict:
    data = self._packer.pack(obs)        # 整个 obs dict 打包成一个 msgpack blob
    self._ws.send(data)                   # 发二进制 ws 帧
    response = self._ws.recv()
    if isinstance(response, str):
        raise RuntimeError(f"Error in inference server:\n{response}")  # 字符串=错误
    return msgpack_numpy.unpackb(response)
```

**序列化细节**（`openpi_client/msgpack_numpy.py:21-31`）：numpy 数组被打包成 `{b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}`。所以 payload dict 里每张图像数组 = 原始字节 + dtype + shape。`prompt`(str) 和 `observation.state`(ndarray) 打在同一 msgpack 消息里。`compression=None`、`max_size=None`（不限）。

- **请求** = 一个 msgpack blob（含整个 obs dict）。
- **响应** = 一个 msgpack blob，含 `{"actions": np.ndarray (horizon,16), "server_timing": {...}}`。
- 连接时服务器先发一条 metadata（服务器配置）。
- 服务器异常时发字符串 traceback → 客户端 `RuntimeError`。

`base_policy.BasePolicy`（`base_policy.py`）只是 ABC：`infer(obs: Dict)->Dict`（line 7），`reset` 空操作（line 11）。

### 3.6 策略服务器侧：π0.5 的输入预处理

**文件**：`gesim/openpi_serving/serve_pi05.py` + `pi05_gesim.py`

服务端入口 `serve_pi05.py` `main()`（line 25-50）：`make_config(asset_id, action_horizon)`（line 37）→ `create_trained_policy(config, checkpoint, default_prompt, device)`（line 39-44）→ `WebsocketPolicyServer(policy, host, port, metadata).serve_forever()`（line 47-50）。

服务端循环（`third_party/openpi/src/openpi/serving/websocket_policy_server.py` `_handler` line 48-83）：连上发 metadata（line 52）→ 循环 `obs = msgpack_numpy.unpackb(recv())`（line 58）→ `action = self._policy.infer(obs)`（line 61）→ 加 `server_timing` → `send(packer.pack(action))`（line 71）。

策略 `_policy_config.create_trained_policy` 应用 `pi05_gesim.py` 定义的数据变换。**`GesimInputs.__call__`**（line 72-96）把扁平 obs dict 映射成模型输入：

- **相机重映射**：`observation.images.head`→`base_0_rgb`，`hand_left`→`left_wrist_0_rgb`，`hand_right`→`right_wrist_0_rgb`（line 74-77），每张经 `_to_hwc_uint8`（line 46-53）→ **`_square_resize_224`（aspect-squash resize 到 224×224，PIL BILINEAR）**（line 56-65）。
- **状态填充**：`observation.state`(16) → `_transforms.pad_to_dim`(32)，`dims[16:]=0`（line 85-87）。`REAL_DIM=16, MODEL_DIM=32`（line 42-43）。
- **prompt**：转发为 `inputs["prompt"]`（line 91-93）。
- **输出键**：`{"image": {3 视角}, "image_mask": {3 True}, "state": (32,), "prompt": str}`（line 89-93）。

下游 openpi 变换（模块 docstring line 7-16）：分位数 q01/q99 归一化 → PaliGemma 分词(200) → 离散状态 token → π0.5 模型。

**`GesimOutputs.__call__`**（line 103-110）：模型输出切片到 16 维，**重排 模型内部 `[L7,R7,Lg,Rg]` → WM `[L7,Lg,R7,Rg]`**（代码见 §2）。所以服务端返回 `{"actions": (horizon,16) float32 WM 布局}`，正是 `OpenPIPolicy.validate_actions` 所期望的。

`DEFAULT_PROMPT`（line 34，烧水壶任务）仅在观测缺 `prompt` 时用；gesim 总是发 `prompt`，故不覆盖实时任务文本。

---

## 4. 接口 B：动作路径（VLA → 仿真环境）

### 4.1 策略输出：(horizon, 16) 动作块

**文件**：`gesim/src/gesim/policies/openpi.py`

`infer()` 返回 `np.ndarray`，shape `(horizon, 16)`，float32，**WM 布局** `[L7_arm(7), L_grip(1), R7_arm(7), R_grip(1)]`（line 96-98）。

`validate_actions`（line 53-60）把 3-D `(1,horizon,16)` 挤到 `(horizon,16)` 并强制 `shape[1]==ACTION_DIM`：

```python
def validate_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError(f"expected actions (horizon, {ACTION_DIM}), got {actions.shape}")
    return actions
```

**action_horizon = 50**（"50 actions per infer"）：`serve_pi05.py:29` 默认 `--action-horizon 50`，传入 `make_config`（`pi05_gesim.py:113-131` `Pi0Config(action_horizon=50)`）。服务端每调用返回 `(50,16)`。π0.5 内部在 32-D 填充动作上运算（`MODEL_DIM=32`），`GesimOutputs` 切到 16 并重排（见 §2）。

### 4.2 compress_action_chunk：50 → 25 的压缩

**文件**：`gesim/src/gesim/action_chunk.py`

π0.5 出 50 行，WM 一次吃 25 行（`chunk_size`）。`compress_action_chunk`（line 21-63）把 `(50,16)` 压到 `(25,16)`，**16 维被区别对待**：

```python
WM_GRIPPER_DIMS = (7, 15)   # line 17-18, WM 布局夹爪列

def compress_action_chunk(actions, target_len, *, gripper_dims=WM_GRIPPER_DIMS):
    ...
    grip = [d % C for d in gripper_dims]          # [7, 15] 夹爪
    cont = [i for i in range(C) if i not in grip] # [0..6, 8..14] 14 个臂关节
    out = np.zeros((target_len, C), dtype=np.float32)
    # 夹爪：最近邻下采样（保留离散开合时序）
    idx = np.round(np.linspace(0, L - 1, target_len)).astype(int).clip(0, L - 1)
    out[:, grip] = actions[idx][:, grip]
    # 连续臂：保留首末行，中间平均池化
    out[0, cont] = actions[0, cont]
    out[-1, cont] = actions[-1, cont]
    if target_len > 2:
        mid = torch.from_numpy(actions[1:-1, cont]).float().T.unsqueeze(0)
        pooled = F.adaptive_avg_pool1d(mid, target_len - 2)
        out[1:-1, cont] = pooled.squeeze(0).T.numpy()
    return out
```

- **夹爪维(7,15)**：`np.linspace` 最近邻下采样，避免平均模糊离散开合指令。
- **连续臂维(0-6, 8-14)**：首末行原样保留，中间 `L-2` 行经 `F.adaptive_avg_pool1d` 池化到 `target_len-2` 行。匹配 WM 服务端自己的预处理（模块 docstring line 7-11）。
- `L < target_len` 抛错（不上采样/填充）；`L == target_len` 返回副本。

**默认 chunk_size**：`WorldModelEnv.__init__`（`env.py:51-66`）`chunk_size=25`，匹配模型 `CHUNK_SIZE=25`（`model.py:119`）与 `WorldModel.chunk_size=25`（`base.py:32`）。故 50→25 = 一个模型块 = 每回合一次 WM 推理。

### 4.3 WorldModelEnv.step：分块循环与状态回传

**文件**：`gesim/src/gesim/env.py:114-179`

```python
def step(self, actions: np.ndarray) -> tuple[Observation, np.ndarray|None, np.ndarray|None, StepInfo]:
    if self._bundle is None:
        raise RuntimeError("call reset() before step()")
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:               # (1) 校验 (L,16)
        raise ValueError(...)
    # (2) 压缩长块到一个模型块 → 每回合一次 WM 推理
    if self._compress_actions and actions.shape[0] > self._chunk_size:
        actions = compress_action_chunk(actions, self._chunk_size)
    frame_parts, state_parts = [], []
    for start in range(0, actions.shape[0], self._chunk_size):           # (3) 分块循环
        chunk = actions[start : start + self._chunk_size]
        if self._band_renderer is not None:                              # (4) 轨迹带渲染
            band, c2w = self._band_renderer.render(chunk)
            self._client.set_episode_traj(np.asarray(band), c2w)
        frames, state = self._client.step(chunk)                         # (5) WM 推理
        n = min(chunk.shape[0], frames.shape[0])
        frame_parts.append(frames[:n])
        if state is not None:
            state_parts.append(state[:n])
    frames = np.concatenate(frame_parts, axis=0)
    state = np.concatenate(state_parts, axis=0) if state_parts else None
    if self._keep_frames:
        self._frames.append(frames)
    # (6) 奖励（见 §5.6）
    reward = progress = None
    if self._reward is not None:
        result = self._reward.evaluate(head_view_frames(frames), self._task)
        reward, progress = result.success, result.progress
    # (7) 下一状态 + 下一观测
    next_state = (wm_state_to_policy_state(state[-1])
                  if state is not None and state.shape[-1] >= ACTION_DIM
                  else wm_state_to_policy_state(actions[-1]))
    self._obs = Observation(images=frame_to_view_images(frames[-1]),
                            state=next_state, task=self._task)
    return self._obs, reward, state, StepInfo(frames=frames, progress=progress)
```

六步要点：
1. **校验**（line 141-142）：`actions` 必须 2-D 且 `shape[1]==16`。
2. **压缩分支**（line 145-146）：`compress_actions=True`（默认）且 `L>25` 时整块压到 `(25,16)`，之后循环只跑一次。
3. **分块循环**（line 150-151）：压缩后单次迭代，`chunk.shape==(25,16)`。
4. **轨迹带分支**（line 152-154）：`conditioning="action"` 时 `self._band_renderer` 是 `PolicyBandRenderer`（`env.py:109`）。每个子块调 `render(chunk)->(band,c2w)`，**先** `set_episode_traj` 上传再 `step`——每步重传以反映**新鲜策略动作**（闭环），非预录轨迹。
5. **WM 推理**（line 155）：`self._client.step(chunk)` 传 `(25,16)` 动作字节到 `/step`。返回 `frames (T,3,V,H,W)` + `state (T,D)`。
6. **next_state**（line 171-175）：`wm_state_to_policy_state(state[-1])`，WM 布局→策略布局，作为下个 `obs.state`。

### 4.4 PolicyBandRenderer：FK 轨迹带渲染（控制机器人本体的核心）

**文件**：`gesim/src/gesim/conditioning/policy_band.py`

`PolicyBandRenderer` 是把 16-D 关节动作块转成视频世界模型所消费的**视觉 + 几何条件**的关键桥梁。

**类与 `render()`**（line 270-296）：

```python
class PolicyBandRenderer:
    def __init__(self, bundle: EpisodeBundle):
        self._kinematics = _default_kinematics()           # CompiledKinematics (_g01_fk.so)
        self._bundle_cache = load_bundle_cache(bundle.path)
        self._bundle_path = bundle.path

    def render(self, actions: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        """(L, 16) actions -> (band (3, V, L, H, W), c2w (V, L, 4, 4)).
        band  : torch.float32 (3, V, L, H, W), values [0,1]
        c2w   : numpy.float32 (V, L, 4, 4) per-frame camera-to-world
        """
        band, c2w, _ = render_policy_traj_from_bundle(
            actions, self._bundle_path,
            kinematics=self._kinematics, bundle_cache=self._bundle_cache)
        return band, c2w
```

返回：
- `band`: `torch.float32` `(3, V=3, L=25, H=384, W=512)`，`[0,1]`。`V=3` 视角，`L=25` 块长，前导 `3`=RGB。`DEFAULT_H/W`（`band.py:61-62`）。
- `c2w`: `np.float32` `(V, L, 4, 4)` per-frame 相机到世界。head 行恒定（相机静止），wrist 行跟随 FK 得到的 link7 运动（`policy_band.py:229-241`）。

**用前向运动学吗？是。** `_default_kinematics()`（`policy_band.py:73-77`）返回 `CompiledKinematics()`，加载**打包编译的 `_g01_fk.so`**（`kinematics.py:14-51`）：

```python
# kinematics.py:14, 33-51
_FK_LIB = Path(__file__).resolve().parent / "_g01_fk.so"
...
def fk_action(self, action16, head_waist):
    """16-D 策略动作 + 4 个恒定 head/waist 关节 -> 左右 EEF 位姿。
    返回两个 (7,) [x,y,z,qx,qy,qz,qw]（标量最后）。"""
    a = np.ascontiguousarray(action16, dtype=np.float64).reshape(-1)
    hw = np.ascontiguousarray(head_waist, dtype=np.float64).reshape(-1)
    ...
    self._fk_action(a.ctypes.data_as(cd), hw.ctypes.data_as(cd),
                    left.ctypes.data_as(cd), right.ctypes.data_as(cd))
    return left, right
```

`.so` 确认存在于 `gesim/src/gesim/conditioning/_g01_fk.so`（~20KB, linux x86_64）。机器人几何、关节布局、策略动作→关节映射全 baked 进编译库。

**FK 调用**在 `_policy_actions16_to_eef14`（`policy_band.py:103-132`）。对每行 `a=actions16[t]` 调 `kinematics.fk_action(a, head_waist_const)` → `(l_pose, r_pose)` 各 `(7,)`，组装 `(L,14)` EEF-rpy `[L_xyz(3), L_rpy(3), L_grip(1), R_xyz(3), R_rpy(3), R_grip(1)]`：

```python
# policy_band.py:121-132
out = np.zeros((L, 14), dtype=np.float32)
for t in range(L):
    a = actions16[t]
    l_pose, r_pose = kinematics.fk_action(a, head_waist_const)
    out[t, 0:3] = l_pose[:3]                                # L EEF xyz
    out[t, 3:6] = _R.from_quat(l_pose[3:]).as_euler("xyz")  # L EEF rpy
    out[t, 6:7] = a[7]                                      # L grip 透传
    out[t, 7:10] = r_pose[:3]                               # R EEF xyz
    out[t, 10:13] = _R.from_quat(r_pose[3:]).as_euler("xyz")# R EEF rpy
    out[t, 13:14] = a[15]                                   # R grip 透传
return out
```

`head_waist_const` 从 `state_joints_0.npy[0,16:20]` 读一次并恒定（`policy_band.py:218`）——闭环中只有臂动（`policy_band.py:17-18,70`）。

**轨迹带代表什么**：`(L,14)` EEF-rpy 位姿 + per-frame `c2w` 喂给 `render_traj`（`band.py:495-538`），用 `c2w` + 针孔内参把每个臂的 EEF 位姿投影到每个相机视角，每帧画：EEF 原点处的**圆**（半径随距离缩放）+ **三色坐标轴棒**（x/y/z）。夹爪开合映射到 colormap 强度（左=Greens，右=Reds）。结果 `(3,V,T,H,W)` float `[0,1]`——一段合成视频条，显示每个相机视角下两个末端执行器在每个未来时刻的预测位置。这就是可视"轨迹带"。

**客户端 `set_episode_traj`**（`transport.py:80-105`）：对带每帧 JPEG 编码，打包 `traj_section + c2w bytes + meta` POST 到 `/set_episode_traj`。服务端（`app.py:119-134`）解码回 `(3,V,T,H,W)` 调 `model.set_episode_traj(traj, c2w)`，存为 `self._episode_traj`（`model.py:473-477,505-535`）供 `inference()` 切片。

### 4.5 关键澄清：没有物理仿真，世界模型是视频扩散

**确认：WM（GE-Sim 2B Cosmos 视频扩散模型）不是物理仿真器。** 没有刚体动力学、没有接触求解、没有关节力矩的前向动力学积分。动作块通过**两个条件通道**（都由 FK 从动作导出）影响生成帧：

**A. 轨迹带（视觉条件）。** `PolicyBandRenderer.render` / `render_band_from_bundle`（`band.py:576-589`）产出 `(3,V,T,H,W)` RGB 条，每未来帧每视角画出两臂投影 EEF 位置（圆+轴棒）。拼到模型条件输入。

**B. 光线图（几何条件，来自 c2w）。** per-frame `c2w (V,T,4,4)` 经 `raymap_from_c2w`（`model.py:683`，来自 `raymap.py`）转成 6 通道光线图（相机原点+光线方向）per pixel/view/frame，给模型 3D 相机位姿感知。

`GeSimV2WorldModel.inference`（`model.py:679-699`）拼接：

```python
traj = torch.cat([mem_traj, future_traj], dim=3).to(dtype=self.dtype)
traj = traj * 2.0 - 1.0                       # [0,1] -> [-1,1]
c2w_stack = torch.cat([mem_c2w, future_c2w], dim=1)
rays = raymap_from_c2w(self.intrinsic, c2w_stack, res=(384, 512))
cond_raw = torch.cat([traj, rays], dim=1)     # (1, 9, V, T, H, W) <- 3 带 + 6 光线
```

条件张量 `cond_raw (1,9,V,T,H,W)`：**3 通道轨迹带 + 6 通道光线图**，跨 `V=3` 视角、`T` 帧平铺。

**C. Pose Expert（动作 token 条件）。** 原始 16-D 动作块另直接喂 Pose Expert（一个与视频协同预测关节状态的 transformer）。`inference()`（`model.py:701-749`）里动作块经 `_normalize_joint`(key="action") 归一化、填到 `CHUNK_SIZE=25`，与历史 action/pose token 拼成 `pose_states (1,58,16)`：

```python
# model.py:745-749
pose_states = (
    torch.cat([history_action, future_action, history_pose, future_pose_noisy], dim=0)
    .unsqueeze(0).to(dtype=self.dtype)
)  # (1, 58, 16) - 58 = 2*POSE_N_PREV + 2*CHUNK_SIZE
```

此处的 16-D 布局是 WM `[L7,Lg,R7,Rg]`（`model.py:124-125,591,704-705`）。

**视频扩散随后生成机器人按带运动的帧。** Cosmos 视频扩散管线（`ACWMCosmos2PosePipeline`，`model.py:56,218`）取 memory video + 9 通道条件（带+光线）+ pose tokens，跑 4 去噪步，输出 `(CHUNK_SIZE,3,V,H,W)` `[0,1]` 帧。**全程无任何物理积分**——模型从训练数据学到渲染与条件带一致的运动。

> **一句话总结"VLA 输出如何控制机器人"**：动作 → FK → EEF 位姿 → 投影成可视轨迹带 + c2w 光线图 + Pose Expert token → 作为条件信号拼到视频扩散模型 → 模型生成机器人按带运动的新帧。"机器人本体"是被渲染的，不是被仿真的。

---

## 5. 接口 C：世界模型服务端路径（:9000 仿真环境）

### 5.1 WorldModelClient HTTP 接口

**文件**：`gesim/src/gesim/client/transport.py`，`class WorldModelClient`（line 22）。一个 client = 一个 episode 会话；构造时立即调 `/init` 拿 `client_id`（line 33）。

两种传输模式：
- `_post_json`（line 150）：`requests.post(..., json=payload, timeout=(10.0, timeout))`，小控制端点。
- `_post_binary`（line 168）：`requests.post(..., data=body, headers={"Content-Type":"application/octet-stream"}, ...)`，带数组的端点。

**方法 ↔ 端点表**：

| Client 方法 (行) | HTTP | Path | Payload 格式 | 响应 |
|---|---|---|---|---|
| `__init__` (28) | POST JSON | `/init` | `{"user_name":"gesim"}` | `{"success":true,"client_id":"<uuid hex>"}` |
| `reset()` (43) | POST JSON | `/reset` | `{"client_id":...}` | `{"success":true}` |
| `set_task(task)` (46) | POST JSON | `/set_task` | `{"client_id":..., "task":task}` | `{"success":true}` |
| `set_camera_params(K,c2w)` (49) | POST JSON | `/set_camera_params` | `{"client_id":..., "intrinsic":K.tolist(), "extrinsic":c2w.tolist()}`（数组为**嵌套 JSON 列表**，line 53/58） | `{"success":true}` |
| `close()` (61) | POST JSON | `/close` | `{"client_id":...}` | `{"success":true}` |
| `set_episode_data(first_frame)` (73) | POST binary | `/set_episode_data` | `pack_block(jpeg)+pack_block(json_meta)`；meta=`{"client_id":..., "frame_shape":list}`；`first_frame` `(3,V,H,W)` float32 | `{"success":true}` |
| `set_episode_traj(traj,c2w)` (80) | POST binary | `/set_episode_traj` | `pack_block(traj_section)+pack_block(c2w.tobytes())+pack_block(json_meta)`；`traj` `(3,V,T,H,W)` 逐帧 JPEG 拼；`c2w` `(V,T,4,4)` **原始 float32 字节(C 序)**；meta=`{"client_id":..., "traj_shape":[...], "c2w_shape":[...]}` | `{"success":true}` |
| `step(actions)` (107) | POST binary | `/step` | `pack_block(actions.tobytes())+pack_block(json_meta)`；meta=`{"client_id":..., "action_shape":list}`；`actions` `(L,16)` float32 **原始字节** | binary: `pack_block(resp_meta_json)+Σ_t pack_block(frame_jpeg)+pack_block(state_bytes)` |

`step` 请求构造（`transport.py:117-122`）：

```python
actions = np.asarray(actions, dtype=np.float32)
if actions.ndim != 2:
    raise ValueError(...)
meta = {"client_id": self.client_id, "action_shape": list(actions.shape)}
body = pack_block(actions.tobytes()) + pack_block(_dumps(meta))
response = self._post_binary("/step", body)
```

`step` 响应解析（`transport.py:124-146`）：

```python
reader = BlockReader(response)
resp_meta = json.loads(reader.read_block().decode("utf-8"))
frame_shape = resp_meta["frame_shape"]  # [T,3,V,H,W]
frames = np.stack(
    [decode_frame_jpeg(reader.read_block(), frame_shape[1:]) for _ in range(frame_shape[0])],
    axis=0)
state_bytes = reader.read_block()
state = (np.frombuffer(state_bytes, dtype=np.float32).reshape(resp_meta["state_shape"]).copy()
         if resp_meta.get("state_shape") else None)
return frames, state
```

返回 `frames (T,3,V,H,W)` float32 `[0,1]`；`state (T,D)` float32 或 `None`。

### 5.2 编解码：瓦片 JPEG + 原始字节（无 base64）

**文件**：`gesim/src/gesim/client/codecs.py`

**全程无 base64。** 两套编码：

- **帧 → 瓦片 JPEG。** `encode_frame_jpeg(frame)`（line 16）：`(3,V,H,W)` float32 `[0,1]` 帧 → 转置成 `(V,H,W,3)` → V 个视角**水平拼接**成一张 `(H, V*W, 3)` uint8 图（line 23）→ JPEG 编码 quality 95。`decode_frame_jpeg(data, shape)`（line 29）逆：解 JPEG → 沿宽 split 成 V 视角 → 转回 `(3,V,H,W)` float32。**多视角帧以一张 JPEG 传输，不是 V 张。**
- **数值数组（actions, c2w）→ 原始 `np.tobytes()`**（`transport.py:121,103`），C 序 float32。服务端 `np.frombuffer(..., dtype=np.float32).reshape(meta["..._shape"])` 重建（`app.py:140,132`）。
- **所有段 4 字节大端长度前缀**：`pack_block(data) = len(data).to_bytes(4,"big") + data`（line 43）。`BlockReader`（line 48）顺序读。
- **metadata → JSON utf-8 字节**，单独一段长度前缀。

### 5.3 服务端 app.py：stdlib http.server

**文件**：`gesim/src/gesim/server/app.py`，`class WorldModelServer`（line 29）。

**框架**：Python stdlib `http.server.BaseHTTPRequestHandler` + `ThreadingHTTPServer`（line 16,51）。**不是 FastAPI/aiohttp/flask**。模块 docstring（line 1-9）："服务器同时只托管一个 episode 会话——新 `/init` 替换前一会话。仅 `/step` 加锁串行化；模型持有所有 episode 状态。"

路由表（`app.py:183-193`）：

```python
_JSON_ROUTES = {
    "/init": "handle_init", "/reset": "handle_reset",
    "/set_task": "handle_set_task", "/set_camera_params": "handle_set_camera_params",
    "/close": "handle_close",
}
_BINARY_JSON_ROUTES = {
    "/set_episode_data": "handle_set_episode_data",
    "/set_episode_traj": "handle_set_episode_traj",
}
```

`/step` 单独处理（`app.py:229`）。GET 路由（`app.py:201-216`）：`/healthz`、`/`（dashboard HTML）、`/api/status`、`/api/preview.jpg`。

**`/step` handler**（`handle_step`，`app.py:136-174`）核心生成路径：

```python
def handle_step(self, body: bytes) -> bytes:
    reader = BlockReader(body)
    action_bytes = reader.read_block()
    meta = json.loads(reader.read_block().decode("utf-8"))
    actions = np.frombuffer(action_bytes, dtype=np.float32).reshape(meta["action_shape"]).copy()
    if actions.shape[0] > self.model.chunk_size:
        raise ValueError(f"action chunk {actions.shape[0]} exceeds model chunk_size {self.model.chunk_size}")
    self.status.set_phase("running")
    with self._step_lock:
        self._require_session(meta)
        result = self.model.step(actions)                    # 模型持有所有状态
    frames = np.asarray(result.frames, dtype=np.float32)
    resp_meta = {"frame_shape": list(frames.shape),
                 "state_shape": list(result.state.shape) if result.state is not None else None}
    out = pack_block(json.dumps(resp_meta).encode("utf-8"))
    for t in range(frames.shape[0]):
        out += pack_block(encode_frame_jpeg(frames[t]))
    out += pack_block(np.asarray(result.state, dtype=np.float32).tobytes()
                      if result.state is not None else b"")
    return out
```

handler **不直接碰** task/first_frame/band——调 `self.model.step(actions)`（line 148），**模型持有所有 episode 状态**。只强制 `actions.shape[0] <= model.chunk_size`（line 141，默认 25）。响应打包：JSON meta 块 + 每生成帧一个 JPEG 块 + 一个原始 state 块。

其余 handler 委托模型：`handle_set_task`→`model.set_task`（line 90）；`handle_set_camera_params`→`model.set_camera_params`（line 100）；`handle_set_episode_data`→`model.set_episode_data`（line 116）；`handle_set_episode_traj`→`model.set_episode_traj`（line 133）；`handle_init`/`handle_reset`/`handle_close`→`model.reset()`（line 78,84,106）。

### 5.4 会话管理：Session 只存 3 个字段

**文件**：`gesim/src/gesim/server/session.py`

`Session` dataclass 极简：

```python
@dataclass
class Session:
    """One connected client. The server hosts at most one at a time."""
    user_name: str
    client_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    task: str = ""
```

**只有 3 字段。** 相机参数、first_frame、当前带、生成帧历史、pose 历史**都不在 Session**——它们在 `GeSimV2WorldModel` 实例上（属性：`self.intrinsic`、`self.c2w`、`self.frame_buffer`、`self._episode_traj`、`self._episode_c2w`、`self.generated_frames`、`self.pose_history_buffer`、`self.action_history_buffer`、`self._chunk_index`）。会话 id 即 `client_id`（uuid4().hex），由 `_require_session`（`app.py:176-180`）校验：不匹配/缺失 → `PermissionError` → HTTP 403。

**同时一会话**：`handle_init`（`app.py:73-80`）在 `_step_lock` 下替换任何活动会话并调 `model.reset()`。`/init` 与 `/step` 共享 `_step_lock`（`app.py:49`），故重连不会在 step 中途重置模型；其余 handler 无锁（单顺序客户端假设）。

**模型 inference 调用链**：`WorldModelServer.handle_step` → `model.step(actions)`（`model.py:479`）→ `self.inference(torch.from_numpy(actions))`（`model.py:485-487`）。`inference` 签名（`model.py:582-586`）：

```python
@torch.no_grad()
def inference(self, action_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
```

**唯一参数是 `action_chunk (L<=25, 16)`。** 其余条件（memory video、轨迹带、c2w、光线图、pose 历史）都从模型状态读——由更早的 `set_episode_data`/`set_episode_traj`/`set_camera_params` 填充。`num_inference_steps` 从 config 读（`model.py:754`）：`num_steps = int(self.config.get("num_inference_steps", 4))` → **4**（`gesim/configs/gesim_v2.yaml`）。管线调用（`model.py:767-798`）：`num_frames=CHUNK_SIZE(25)`、`n_view=N_VIEW(3)`、`num_inference_steps=4`、`return_pose=True`、`distilled_sampling=True`、`inference_sigmas=DISTILL_SIGMA_SCHEDULE=[1.0,0.9375,0.8333,0.625]`（`model.py:167`，4 步蒸馏采样器）。

### 5.5 帧生成与状态返回：25 帧 × 4 去噪步

**文件**：`gesim/src/gesim/models/gesim_v2/model.py`。常量（line 115-126）：

```python
SAMPLE_H = 384
SAMPLE_W = 512
N_VIEW = 3
N_PREV = 4
CHUNK_SIZE = 25
TEMPORAL_DOWN_RATIO = 4
SPATIAL_DOWN_RATIO = 8
POSE_DIM = 16
```

**帧 shape**：`inference` 返回 `frames (CHUNK_SIZE,3,V,H,W)` = **`(25,3,3,384,512)`** float32 `[0,1]`（`model.py:810-811,834`）：

```python
frames = rearrange(raw_frames, "v c t h w -> t c v h w")
frames = (frames.clamp(-1.0, 1.0) + 1.0) / 2.0  # -> [0,1]
```

`raw_frames` 来自管线 `(V,3,T,H_m,W_m)` `[-1,1]`（line 802），T=25。

**状态 shape**：`(CHUNK_SIZE, POSE_DIM)` = **`(25,16)`** float32（`model.py:816-819`）。是 **Pose Expert 头**的 16-D 绝对关节预测，WM 布局 `[L7,Lg,R7,Rg]`，用 `state` 归一化统计反归一化：

```python
pose_pred = getattr(output, "poses", None)
if pose_pred is not None:
    state_norm = pose_pred[:, history_token_num:, :].squeeze(0)  # (25,16)
    state = self._denormalize_joint(state_norm.to(dtype=torch.float32), key="state")
```

**截断到请求长度**：`step()`（`model.py:479-492`）内部始终跑满 25 帧生成，再截到 `n=actions.shape[0]`：

```python
n = int(actions.shape[0])
return StepResult(
    frames=frames[:n].cpu().numpy().astype(np.float32),
    state=state[:n].cpu().numpy().astype(np.float32) if state is not None else None,
)
```

**确认：25 帧/块，4 去噪步。** `gesim_v2.yaml` 的 `num_inference_steps:4` + `distilled_sampling:true`；`model.py` 的 `CHUNK_SIZE=25` + `DISTILL_SIGMA_SCHEDULE`(4 项)。

**服务端 HTTP 响应打包**（`app.py:150-165`，见 §5.3 代码）：`out = pack_block(resp_meta_json) + Σ_t pack_block(encode_frame_jpeg(frames[t])) + pack_block(state_bytes)`。`resp_meta={"frame_shape":[T,3,V,H,W], "state_shape":[T,D]|null}`。每 `frames[t]` `(3,V,H,W)` 经 `encode_frame_jpeg` 成瓦片 JPEG。最后一帧 JPEG 还存为 dashboard 预览（`app.py:158,171`）。

### 5.6 奖励/裁判回环闭合

**文件**：`gesim/src/gesim/env.py` `step` line 166-169：

```python
reward = progress = None
if self._reward is not None:
    result = self._reward.evaluate(head_view_frames(frames), self._task)
    reward, progress = result.success, result.progress
```

紧跟 `frames, state = self._client.step(chunk)`（line 155）之后、同一 `step()` 内，**每步**执行（Stage 1: 3 demo×8 step = 24 次环内调用）。reward client 在构造时接入：`WorldModelEnv(reward=mimo, ...)`（`run_stage1_eval.py:40`）。

**`head_view_frames(frames)`** —— `types.py:63-69`：

```python
def head_view_frames(frames: np.ndarray) -> np.ndarray:
    """Extract the head view of (T, 3, V, H, W) frames as (T, H, W, 3) uint8."""
    frames = np.asarray(frames, dtype=np.float32)
    ...
    head = np.clip(frames[:, :, 0], 0.0, 1.0)        # 只取 head 视角（V 轴 idx 0）
    return (head.transpose(0, 2, 3, 1) * 255.0).round().astype(np.uint8)
```

**只提取 head 相机视角**（视角顺序 `("head","left_wrist","right_wrist")`，`types.py:16`，取 idx 0），返回 `(T,H,W,3)` uint8 给裁判。wrist 视角不参与判分。

**`RewardClient` Protocol** —— `gesim/src/gesim/rewards/base.py`：

```python
@dataclass(frozen=True)
class RewardResult:
    success: np.ndarray   # (T,) float32 每帧成功概率
    progress: np.ndarray  # (T,) float32 每帧任务进度

@runtime_checkable
class RewardClient(Protocol):
    def evaluate(self, head_frames: np.ndarray, task: str) -> RewardResult: ...
```

`evaluate` 取 `(T,H,W,3)` uint8 head 帧 + task 字符串；返回 `RewardResult`，`success`/`progress` 均 `(T,)` float32。

**实际实现 `MiMoRewardClient`** —— `/mnt/GE-Sim-V2-tour/scripts/vlm_reward_client.py`：
- 模块加载断言（line 252）：`assert isinstance(MiMoRewardClient(), RewardClient)`——强制 Protocol。
- `evaluate`（line 99-112）返回 `(T,)` float32 的 success/progress。
- 通过 `WorldModelEnv(args.server, reward=mimo, ...)` 接入（`run_stage1_eval.py:40`），每 `env.step` 调用（`env.py:167`）。永不抛异常——缺 key/网络错误时回退启发式帧差（见 CLAUDE.md "fail-safe by design"）。

### 5.7 服务端启动与健康检查

**启动器** —— `gesim/src/gesim/server/__main__.py`：
- CLI（line 53-66）：`python -m gesim.server --model gesim_v2 --config configs/gesim_v2.yaml --host 0.0.0.0 --port 9000`。默认 `--port 9000`（line 60）、`--host 0.0.0.0`（line 59）。`gesim_v2` 必须带 `--config`（line 69-70）。
- 流程（line 72-86）：`config = yaml.safe_load(...)`；`model = get_world_model(args.model).from_config(config)`（line 77，注册表 `"gesim_v2"`→`GeSimV2WorldModel`，`base.py:66`）；`server = WorldModelServer(model, host, port, model_name)`；`server.serve_forever()`。
- `serve_forever`（`app.py:60-62`）：`ThreadingHTTPServer((host,port)).serve_forever()`。

**`/healthz`** —— `app.py:203-204`（仅 GET）：

```python
if path == "/healthz":
    self._send_json(200, {"status": "ok"})
```

**`launch_services.py` 启动** —— `/mnt/GE-Sim-V2-tour/scripts/launch_services.py`：
- `start_world_model()`（line 54-60）：
  ```python
  cmd = ["python", "-m", "gesim.server", "--model", "gesim_v2",
         "--config", "configs/gesim_v2.yaml", "--host", "0.0.0.0", "--port", "9000"]
  proc = _conda_run("gesim", cmd, WM_LOG)
  ```
- `_conda_run`（line 43-51）：`["conda","run","--no-capture-output","-n","gesim", *cmd]`，设 `envp["CUDA_VISIBLE_DEVICES"]="0"`（line 47）、`PYTHONPATH=gesim/openpi_serving:...`（line 48），cwd=`GESIM_DIR`。PID 写 `outputs_stage1/logs/world_model.pid`。
- 探测（line 80-85）：`urllib.request.urlopen(f"{WM_URL}/healthz", timeout=5)` → `r.status==200`。`WM_URL="http://127.0.0.1:9000"`（line 33）。

> **坑提示（来自 CLAUDE.md）**：`no_proxy="*"` 是 load-bearing——localhost quickqservice 代理(127.0.0.1:10900)对直连 `127.0.0.1:9000` 会 503。`run_stage1.sh`/`run_stage3.sh` 都 export 它。

---

## 6. 完整数据流图

```
╔══════════════════════════════════════════════════════════════════════════════════════╗
║  闭环驱动进程 (run_stage1_eval.py / run_stage3_batch_eval.py)                        ║
║  WorldModelEnv(server=:9000, reward=MiMoRewardClient, compress_actions=True)         ║
║  OpenPIPolicy(url=ws://localhost:8000)                                               ║
╚══════════════════════════════════════════════════════════════════════════════════════╝
        │ reset(bundle, conditioning="action")
        │   client.reset -> /reset ; set_task -> /set_task
        │   set_camera_params -> /set_camera_params (intrinsic/extrinsic as JSON lists)
        │   set_episode_data -> /set_episode_data (first_frame (3,V,H,W) as tiled JPEG)
        │   PolicyBandRenderer(bundle) 构造 (加载 _g01_fk.so)
        ▼
   obs0 = bundle.first_observation(task)   [images: 3×(H,W,3)uint8, state:(16,)policy, task:str]
        │
        │ ┌─────────────────── 每步循环 (Stage1: ×8) ───────────────────┐
        ▼ │                                                                  │
   OpenPIPolicy.infer(obs)                                                    │
        │ build_openpi_payload(obs) -> flat dict:                            │
        │   {"observation.state":(16,)f32 policy布局,                         │
        │    "prompt":str,                                                    │
        │    "observation.images.head":(H,W,3)uint8,                          │
        │    "observation.images.hand_left":(H,W,3)uint8,                     │
        │    "observation.images.hand_right":(H,W,3)uint8}                    │
        │   (原始 numpy 数组, 此层无编码)                                      │
        ▼                                                                    │
   WebsocketClientPolicy.infer(payload)  ─── WS :8000 (msgpack-numpy 二进制) ───► [策略服务器]
        │   pack(dict): ndarray -> {__ndarray__,data:tobytes,dtype,shape}      │  π0.5 服务端:
        │   ws.send(bytes)                                                      │  GesimInputs:
        │                                                                      │   head/hand_L/hand_R
        ▼   resp = msgpack_numpy.unpackb(recv)                                 │    -> base_0_rgb/
   actions = validate_actions(result["actions"])  (50,16) f32 WM布局           │       left_wrist_0_rgb/
        │   [GesimOutputs 已在服务端重排 模型[L7,R7,Lg,Rg]->WM[L7,Lg,R7,Rg]]     │       right_wrist_0_rgb
        │                                                                      │   _square_resize_224 (224×224)
        ▼                                                                      │   state pad 16->32 (零填)
   compress_action_chunk(actions, 25)  ─► (25,16) WM布局                        │   quantile q01/q99 norm
        │   夹爪(7,15)最近邻; 臂(14维)首末保留+中间avg-pool                      │   PaliGemma tokenize
        ▼                                                                      │   [π0.5 模型] -> (50,32)
   WorldModelEnv.step(actions)                                                 │   GesimOutputs: 切16+重排
        │   校验 (L,16); 已压缩                                                │  ◄── resp {"actions":(50,16),
        │   ┌─ PolicyBandRenderer.render(chunk (25,16)) ─────────────┐         │       "server_timing":{...}}
        │   │  fk_action(actions16[t], head_waist_const) [_g01_fk.so] │                   │
        │   │   -> (l_pose,r_pose) 各 (7,)[x,y,z,qx,qy,qz,qw]        │                   │
        │   │  组装 (25,14) EEF-rpy + per-frame c2w                   │                   │
        │   │  render_traj: 投影 EEF 到每视角, 画圆+轴棒              │                   │
        │   │  -> band (3,V=3,L=25,H=384,W=512) f32 [0,1]            │                   │
        │   │  -> c2w  (V=3,L=25,4,4) f32                            │                   │
        │   └────────────────────────────────────────────────────────┘                   │
        │   client.set_episode_traj(band,c2w) ── HTTP /set_episode_traj ──► [WM :9000]
        │      (band 逐帧 JPEG 拼; c2w 原始 float32 字节; 4B 长度前缀块)        │
        │                                                                      ▼
        │   client.step(chunk (25,16)) ──────── HTTP /step (octet-stream) ──► [WM :9000]
        │      pack_block(actions.tobytes())+pack_block(json meta)            │  handle_step:
        │                                                                      │   actions=frombuffer().reshape()
        │                                                                      │   check <=chunk_size(25)
        │                                                                      │   model.step(actions):
        │                                                                      │    inference(action_chunk):
        │                                                                      │     cond_raw = cat([band(3ch),
        │                                                                      │                raymap_from_c2w(6ch)])
        │                                                                      │              (1,9,V,T,H,W)
        │                                                                      │     pose_states = cat(hist_act,
        │                                                                      │       future_act,hist_pose,
        │                                                                      │       future_pose_noisy)(1,58,16)
        │                                                                      │     Cosmos 视频扩散 4 去噪步
        │                                                                      │      -> frames (25,3,3,384,512)
        │                                                                      │      -> state  (25,16) [L7,Lg,R7,Rg]
        │                                                                      │   resp = meta_json +
        │                                                                      │     Σ_t tiled_JPEG(frames[t]) +
        │                                                                      │     state.tobytes()
        │   ◄────────── frames (T,3,V,H,W) f32[0,1] + state (T,16) ──────────┘
        │
        │   reward = MiMoRewardClient.evaluate(head_view_frames(frames), task)
        │      head_view_frames: (T,3,V,H,W)->(T,H,W,3)uint8 [仅 head 视角]
        │      -> RewardResult(success=(T,)f32, progress=(T,)f32)  [远程 VLM, 环内]
        │
        │   next_state = wm_state_to_policy_state(state[-1])  WM->policy 布局
        │   next_obs = Observation(images=frame_to_view_images(frames[-1]),
        │                          state=next_state, task=task)
        │      frame_to_view_images: (3,V,H,W)f32 -> 3×(H,W,3)uint8
        │                                                                      │
        └────────── next_obs 回灌 π0.5 ─────────────────────────────────────────┘
```

---

## 7. 接口契约速查表

### 7.1 端点/调用映射

| Client 方法 | HTTP/WS | Path | 服务端 handler | 模型调用 |
|---|---|---|---|---|
| `WorldModelClient.__init__` | POST JSON | `/init` | `handle_init` | `model.reset()` |
| `reset()` | POST JSON | `/reset` | `handle_reset` | `model.reset()` |
| `set_task` | POST JSON | `/set_task` | `handle_set_task` | `model.set_task(task)` |
| `set_camera_params` | POST JSON | `/set_camera_params` | `handle_set_camera_params` | `model.set_camera_params(K,c2w)` |
| `set_episode_data` | POST binary | `/set_episode_data` | `handle_set_episode_data` | `model.set_episode_data(frame)` |
| `set_episode_traj` | POST binary | `/set_episode_traj` | `handle_set_episode_traj` | `model.set_episode_traj(traj,c2w)` |
| `step` | POST binary | `/step` | `handle_step` | `model.step(actions)`→`inference(action_chunk)` |
| `close` | POST JSON | `/close` | `handle_close` | `model.reset()` |
| - | GET | `/healthz` | `do_GET` | - (`{"status":"ok"}`) |
| `WebsocketClientPolicy.infer` | WS binary | `ws://:8000` | `_handler` | `policy.infer(obs)` (π0.5) |

### 7.2 关键数组形状/类型

| 边界 | 形状 | dtype | 范围/布局 |
|---|---|---|---|
| `EpisodeBundle.first_frame` | `(3, V=3, H, W)` | float32 | `[0,1]` RGB-CHW, 视角=head,left,right |
| `Observation.images[view]` | `(H, W, 3)` | uint8 | 0-255 HWC RGB |
| `Observation.state` | `(16,)` | float32 | 策略布局 `[L7(7),R7(7),Lg,Rg]` |
| `build_openpi_payload` 图像值 | `(H,W,3)` | uint8 | 0-255 HWC RGB |
| `build_openpi_payload` 状态值 | `(16,)` | float32 | 策略布局 |
| WS msgpack 线上: 每个 ndarray | `{__ndarray__,data,dtype,shape}` | bytes | `tobytes()` |
| π0.5 服务端图像→模型 | `(224,224,3)` | uint8 | aspect-squash, HWC RGB |
| π0.5 服务端状态→模型 | `(32,)` | float32 | dims[16:]=0 |
| π0.5 模型内部动作 | `(50, 32)` 填充 | - | `[L7,R7,Lg,Rg]`+zeros |
| π0.5 服务端输出（GesimOutputs 后） | `(50, 16)` | float32 | WM 布局 `[L7,Lg,R7,Rg]` |
| `OpenPIPolicy.infer` 返回 | `(50, 16)` | float32 | WM 布局 |
| `compress_action_chunk` 出 | `(25, 16)` | float32 | WM 布局 (夹爪 7,15) |
| FK 输入 `fk_action` | `(>=16,)` | float64 | WM 布局 |
| 轨迹带 `band` | `(3, V=3, L=25, 384, 512)` | float32/torch | `[0,1]` |
| `c2w` | `(V=3, L=25, 4, 4)` | float32 | - |
| WM `/step` payload actions | `(25, 16)` | float32 | WM 布局, 原始字节 |
| `state` from `/step` | `(25, 16)` | float32 | WM 布局 `[L7,Lg,R7,Rg]` (Pose Expert 预测) |
| WM 生成 `frames` | `(25, 3, 3, 384, 512)` | float32 | `[0,1]` (T,RGB,V,H,W) |
| `wm_state_to_policy_state` 出 | `(16,)` | float32 | 策略布局 `[L7,R7,Lg,Rg]` |
| `head_view_frames` 出（给裁判） | `(T, H, W, 3)` | uint8 | 仅 head 视角 |
| `RewardResult.success/progress` | `(T,)` | float32 | - |

### 7.3 16-D 布局速查

| 布局 | 0-6 | 7 | 8-14 | 15 | 边界 |
|---|---|---|---|---|---|
| 模型内部 | L7_arm | R7_arm | R7_arm+L_grip | R_grip | π0.5 输出 |
| **WM 动作/状态** | L7_arm | **L_grip** | R7_arm | R_grip | `env.step`/`/step`/FK/`state` 返回 |
| 策略输入状态 | L7_arm | R7_arm | R7_arm | L_grip@14,R_grip@15 | `Observation.state`/`:8000` payload |

---

## 8. 常见疑问解答

**Q1: 图像到底怎么传进 VLA 的？**
A: WM 每步生成 `(T,3,V,H,W)` float 帧 → 取最后帧 `frames[-1]` → `frame_to_view_images` 拆成 3 个 `(H,W,3)` uint8 → `Observation.images` → `build_openpi_payload` 展平成点分键 dict → **msgpack-numpy 二进制**经 WS :8000 → 服务端 `_square_resize_224` 到 224×224 → π0.5。客户端**不**做 resize/编码，resize 在服务端。

**Q2: VLA 输出怎么"控制"机器人？是物理仿真吗？**
A: **不是物理仿真。** 动作 → FK（`_g01_fk.so`）→ EEF 位姿 → 投影成可视轨迹带 + c2w 光线图 + Pose Expert token → 作为**条件信号**拼到 Cosmos 视频扩散模型 → 生成机器人按带运动的新帧。"机器人"是被视频模型渲染的，不是被物理引擎仿真的。没有任何力/接触/积分求解。

**Q3: 为什么有这么多 16-D 布局？**
A: 三方约定不同：π0.5 模型内部 `[L7,R7,Lg,Rg]`；gesim WM 约定 `[L7,Lg,R7,Rg]`（夹爪与臂交错）；策略输入状态 `[L7,R7,Lg,Rg]`（夹爪在末）。`GesimOutputs`（服务端）和 `wm_state_to_policy_state`（客户端 env.step 末尾）在边界重排。`WM_GRIPPER_DIMS=(7,15)` 锚定 WM 布局的夹爪位置。

**Q4: π0.5 一次出 50 个动作，但 WM 一次只要 25，怎么办？**
A: `compress_action_chunk(actions, 25)`：夹爪维(7,15)最近邻下采样保离散开合时序；14 个臂维保留首末行、中间 `adaptive_avg_pool1d` 平均池化。匹配 WM 服务端自己的预处理。`compress_actions=True`（默认）下每回合一次 WM 推理。

**Q5: WM :9000 用什么框架？数据怎么编码？**
A: stdlib `http.server`（非 FastAPI）。**无 base64**。帧 = 瓦片 JPEG（V 视角水平拼成一张图，quality 95）；数值数组 = 原始 `np.tobytes()` float32 C 序；metadata = JSON utf-8；所有段 4 字节大端长度前缀。

**Q6: 裁判（MiMo）看哪些视角？**
A: **只看 head 视角**。`head_view_frames(frames)` 从 `(T,3,V,H,W)` 取 V 轴 idx 0（head），返回 `(T,H,W,3)` uint8。wrist 视角不参与判分。

**Q7: 服务器同时能服务几个会话？**
A: **一个。** `Session` 只存 `{user_name, client_id, task}`；所有重状态（帧历史、轨迹带、pose 历史）在 `GeSimV2WorldModel` 实例上。新 `/init` 在 `_step_lock` 下替换前一会话并 `model.reset()`。

**Q8: `state` 返回的是什么？**
A: Pose Expert 头的 16-D 绝对关节预测，`(25,16)` float32，WM 布局。`env.step` 取 `state[-1]` 经 `wm_state_to_policy_state` 重排成策略布局，作为下个 `obs.state`。若模型无 state 返回，退化用 `actions[-1]` 重排。

**Q9: 为什么连不上 :9000 或调用挂住？**
A: localhost quickqservice 代理(127.0.0.1:10900)对直连 `127.0.0.1:9000` 会 503/挂起。必须 `export no_proxy="*"`（Stage 1/3 均如此）。健康检查 `GET /healthz`。

**Q10: 图像分辨率是多少？**
A: 类型不固定。Stage 1 demo = 384(H)×512(W)（env docstring "3x384x512"）；Stage 3 R2E2R 原生 = 294×518。WM 模型常量 `SAMPLE_H=384, SAMPLE_W=512`。π0.5 服务端统一 `_square_resize_224` 到 224×224。

---

> **文档结束。** 本文档所有结论均来自源码（`gesim/src/gesim/`、`gesim/openpi_serving/`、`gesim/third_party/openpi/packages/openpi-client/`、`scripts/`），关键处标注 `文件:行号`。其他工程师可据此理解接口契约；其他 agent 可据此复现/扩展闭环。
