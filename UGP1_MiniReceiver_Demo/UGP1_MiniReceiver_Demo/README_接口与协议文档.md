# UGP1 安全加密对外输出 —— 接收端测试小程序与接口协议文档

本工具包（`UGP1_MiniReceiver_Demo`）是 **真假图形与蘑菇换位联合监控中心 (`UnifiedMonitor`)** 的「安全加密对外输出 (`ipc_only`)」配套独立接收端测试小程序与二次开发 SDK。

当主程序控制模式切换为 **「安全加密对外输出」** 时，主程序**不执行任何本机鼠标移动或点击**，而是将算法计算好的拟人化平滑轨迹点、点击时机以及小游戏状态，通过 **Windows 本地命名管道 (Named Pipe)** 以 **X25519 ECDHE + 256-bit PSK HMAC 双向认证 + AES-256-GCM 逐帧认证加密 (`UGP1` 协议)** 实时推送给外部接收端（例如您的自定义脚本、独立控鼠进程、硬件键鼠盒子上位机等）。

---

## 一、快速开始（使用本包自带的接收端测试小程序）

### 1. 目录结构说明

```text
UGP1_MiniReceiver_Demo/
├── UGP1_MiniReceiver.exe       # 原生 Win32 无黑窗启动器（双击即用）
├── start_receiver.bat          # 命令行启动脚本（自动检索系统 PATH 中的 Python）
├── mini_receiver.py            # 可视化 GUI + 命令行 CLI 接收端主程序（含 MiniReceiverController 高层类与 UIPI 权限检测）
├── example_custom_receiver.py  # 最小化自定义 Python 接入示例代码
├── secure_ipc.py               # UGP1 命名管道客户端与服务端完整协议实现
├── openssl_crypto.py           # 零第三方依赖的 OpenSSL 3.0 (libcrypto-3.dll) ctypes 密码学封装
├── bin/
│   └── libcrypto-3.dll         # 内置 OpenSSL 3.0 动态库（无需 pip install cryptography 即可运行）
└── README_接口与协议文档.md      # 本文档
```

### 2. 三步联调测试流程

1. **在主程序开启「安全加密对外输出」并复制密钥**：
   - 启动 `UnifiedMonitor.exe` 并打开网页控制台（`http://127.0.0.1:8126`）。
   - 在右侧 **「输出控制方式」** 卡片中，点击切换为 **「🔐 安全加密对外输出」**。
   - 点击 **「📋 复制配对密钥」** 按钮（复制 64 位十六进制配对密钥 `token_hex`，该密钥同时保存在 `runtime/ipc_secret.key`）。
2. **启动接收端测试小程序**：
   - 双击运行 `start_receiver.bat`（或执行 `python mini_receiver.py`）。
   - 点击界面上的 **「📋 粘贴剪贴板密钥」**，然后点击 **「⚡ 连接加密管道」**（若本工具包放在主程序同级目录，会自动读取 `runtime/ipc_secret.key` 并自动连接）。
3. **观察实时解密数据与测试控鼠**：
   - 连接成功后，状态栏显示 `✅ 已建立加密连接 (X25519 + AES-256-GCM)`。
   - 界面下半部分会实时显示解密后的 JSON 数据帧、是否处于小游戏（`in_minigame`）、动作指令（`NONE` / `MOVE` / `CLICK`）及坐标。
   - 如需验证坐标点击效果，勾选右上角 **「启用本机测试控鼠 (F7 紧急停止)」** 即可由接收端执行物理鼠标移动与点击；随时按键盘 **`F7`** 可一键紧急中断控鼠。

### 3. 命令行无界面模式 (Headless CLI)

```powershell
# 仅在终端实时打印解密后的坐标与状态（不移动鼠标）
python mini_receiver.py --headless --token-hex <64位十六进制配对密钥>

# 终端运行并开启测试鼠标移动与点击
python mini_receiver.py --headless --execute --token-hex <64位十六进制配对密钥>
```

---

## 二、Python 二次开发接口说明（SDK 接入方式）

如果您使用 Python 编写自己的外部控制程序，只需将本目录下的 `secure_ipc.py`、`openssl_crypto.py` 和 `bin/libcrypto-3.dll` 复制到您的项目中，即可通过以下两种方式接入：

### 方式 A：使用底层 `SecureIpcClient`（最灵活，推荐自定义脚本使用）

参考 `example_custom_receiver.py`，仅需约 30 行代码即可阻塞式读取每一帧实时解密字典：

```python
from secure_ipc import MSG_ENCRYPTED_DATA, SecureIpcClient, derive_pipe_name

TOKEN_HEX = "在此填入从网页端复制的64位HEX密钥"

# 1. 根据配对密钥派生动态管道名 (\\.\pipe\ugp1_<sha256[:20]>)
pipe_name = derive_pipe_name(TOKEN_HEX)

# 2. 连接并完成 X25519 + PSK HMAC 三步双向认证握手
client = SecureIpcClient(token_hex=TOKEN_HEX, pipe_name=pipe_name)
client.connect(timeout_sec=2.5)

last_click_id = -1
try:
    while True:
        # 3. 阻塞读取下一帧并自动完成 AES-256-GCM 验签解密与防重放校验
        msg_type, payload = client.read_frame(timeout_sec=1.5)
        if msg_type != MSG_ENCRYPTED_DATA:
            continue  # 忽略 0x11 心跳保活帧

        # 4. 判断当前是否处于小游戏中
        if not payload.get("in_minigame"):
            continue

        action = payload.get("action")          # "NONE" | "MOVE" | "CLICK"
        action_id = payload.get("action_id", 0) # 单调递增的动作批次 ID
        screen_pt = payload.get("screen_point") # 桌面绝对坐标 [sx, sy]
        client_pt = payload.get("client_point") # 游戏窗口客户区坐标 [cx, cy]

        if action == "MOVE" and screen_pt:
            sx, sy = screen_pt
            # TODO: 调用您的硬件键鼠盒 / 自定义鼠标移动接口移动到 (sx, sy)
        elif action == "CLICK" and screen_pt:
            if action_id != last_click_id:
                last_click_id = action_id
                sx, sy = screen_pt
                # TODO: 调用您的左键点击接口在 (sx, sy) 点击一次
finally:
    client.close()
```

### 方式 B：使用 `MiniReceiverController`（自带后台重连线程与回调）

```python
import time
from mini_receiver import MiniReceiverController

def my_on_frame(payload: dict):
    if payload.get("in_minigame") and payload.get("action") != "NONE":
        print(f"收到动作: {payload['action']} 屏幕坐标={payload['screen_point']}")

ctrl = MiniReceiverController(
    pipe_name="auto",
    token_hex="在此填入64位HEX密钥",
    execute_mouse=False,          # False=仅接收回调，不调用系统鼠标
    on_frame_callback=my_on_frame # 每收到一帧加密数据自动触发回调
)
ctrl.start()

while True:
    time.sleep(1.0)
```

---

## 三、JSON 数据帧字段完整字典（Payload Schema v1）

每个 `MSG_ENCRYPTED_DATA (0x10)` 帧解密后为一个 UTF-8 编码的 JSON 对象，结构如下：

```json
{
  "v": 1,
  "seq": 1042,
  "ts": 1762788000.123456,
  "perf_ns": 849201928374600,
  "mono_ns": 849201928374600,
  "running": true,
  "in_minigame": true,
  "game_type": "mushroom",
  "phase": "SELECT",
  "game_number": 1,
  "round_id": 2,
  "target_hwnd": 1312456,
  "client_rect": [100, 100, 1366, 768],
  "action": "CLICK",
  "action_id": 15,
  "slot": 3,
  "client_point": [742, 468],
  "screen_point": [842, 568]
}
```

### 字段详细说明表

| 字段名 | 类型 | 取值示例 / 范围 | 详细含义说明 |
| :--- | :--- | :--- | :--- |
| `v` | `int` | `1` | 载荷协议版本号，当前固定为 `1`。 |
| `seq` | `int` | `1, 2, 3, ...` | 应用层递增帧序号（与底层 GCM 帧头中的 `seq_id` 一致），每次新连接从 `1` 开始严格单调递增。 |
| `ts` | `float` | `1762788000.123` | 发送端 Unix 时间戳（秒，`time.time()`）。 |
| `perf_ns` | `int` | `849201928374600` | 发送端高精度性能计数器纳秒（`time.perf_counter_ns()`，底层为 Win32 `QueryPerformanceCounter`），同机接收端可用 `(time.perf_counter_ns() - perf_ns) / 1e6` 精确计算毫秒级单向传输延迟。 |
| `mono_ns` | `int` | `849201928374600` | 与 `perf_ns` 同步的发送端高精度单调时钟纳秒（`time.perf_counter_ns()`，保留向后兼容）。 |
| `running` | `bool` | `true` / `false` | 主程序监控管线是否正在运行。 |
| **`in_minigame`** | **`bool`** | **`true` / `false`** | **【核心状态位】当前是否正处于小游戏活跃状态**：<br>• `true`：当前检测到正在进行「真假图形」或「蘑菇换位」小游戏；<br>• `false`：当前未进入小游戏或处于空闲等待界面。**接收端应仅在 `in_minigame == true` 时响应动作指令。** |
| **`game_type`** | `str` | `"shapes"` \| `"mushroom"` \| `"none"` | 当前活跃的小游戏类型：<br>• `"shapes"`：真假图形（测谎仪图形追踪）<br>• `"mushroom"`：蘑菇换位小游戏<br>• `"none"`：当前未处于任何小游戏中 |
| **`phase`** | `str` | 见右侧说明 | 当前小游戏子阶段：<br>• **真假图形 (`shapes`)**：`"COUNTDOWN"`（开局倒计时锁定真目标） \| `"ACTIVE"`（图形移动追踪中） \| `"IDLE"`<br>• **蘑菇换位 (`mushroom`)**：`"REVEAL"`（开局亮出真蘑菇） \| `"PREPARE"`（准备阶段） \| `"START"`（开始交换） \| `"SHUFFLE"`（交换动画跟踪期） \| `"SELECT"`（答题倒计时可点击期） \| `"RESULT"`（结算确认期） |
| `game_number` | `int` | `0, 1, 2, ...` | 当前监控会话累计小游戏局数编号。 |
| `round_id` | `int` | `0` ~ `4` | 蘑菇换位当前轮次编号（`1`~`4` 对应第 1~4 轮；真假图形或未开局时为 `0`）。 |
| `target_hwnd` | `int` | `1312456` (`0` 表示无) | 当前绑定的目标游戏窗口句柄 (`HWND`)。如果是离线视频回放测试，此值为 `0`。注意：若目标游戏以管理员权限运行（High Integrity），本机测试控鼠接收端也需右键「以管理员身份运行」以避免被 Windows UIPI 拦截。 |
| `client_rect` | `list[int]` \| `null` | `[left, top, width, height]` | 目标窗口客户区（Client Area）在桌面屏幕坐标系下的 `[左上角X, 左上角Y, 客户区宽度, 客户区高度]`。 |
| **`action`** | `str` | `"NONE"` \| `"MOVE"` \| `"CLICK"` | **【核心动作指令】当前帧要求接收端执行的鼠标动作**：<br>• `"NONE"`：当前帧仅同步状态/坐标，**无需**操作鼠标；<br>• `"MOVE"`：将鼠标移动到 `screen_point`（或 `client_point`）；主程序已内置拟人化平滑插值，按帧流式发送平滑路径点，接收端直接设置光标位置即可呈现平滑移动；<br>• `"CLICK"`：在目标位置执行鼠标左键单击（主要用于蘑菇换位进入 `"SELECT"` 答题期或结算确认框移至目标位置后触发点击）。 |
| **`action_id`** | `int` | `0, 1, 2, ...` | **【动作去重序号】** 每当产生一次新的独立点击动作时递增（每次开启监视从 `1` 开始递增）。**接收端在处理 `"CLICK"` 时应记录上一次执行过的 `action_id`，对相同的 `action_id` 只执行一次左键点击；同时在新连接建立（`seq <= 1`）、停止监视（`running == false`）或 `action_id < last_click_id` 时自动重置去重记录，避免重启捕获后首击被吞。** |
| `slot` | `int` \| `null` | `1` ~ `4` 或 `null` | 蘑菇换位小游戏中当前锁定的真蘑菇槽位编号（从左到右为 `1, 2, 3, 4`）；真假图形或无目标时为 `null`。 |
| **`client_point`** | `list[int]` \| `null` | `[cx, cy]` 或 `null` | **窗口客户区相对坐标**（相对于游戏窗口左上角 `(0, 0)` 的像素坐标 `[cx, cy]`）。若您的外部控制器使用窗口内部相对坐标（如后台消息或内部坐标映射），请直接使用此字段。 |
| **`screen_point`** | `list[int]` \| `null` | `[sx, sy]` 或 `null` | **桌面屏幕绝对坐标**（`[sx, sy]`，已由主程序通过 `ClientToScreen` 转换好）。若您的外部控制器使用全局屏幕坐标（如 `SetCursorPos`、`SendInput`、硬件键鼠驱动），请直接使用此字段。 |

---

## 四、底层二进制加密协议规范（UGP1 Wire Protocol）

如果您希望使用 **C++ / C# / Rust / Go** 等其他语言直接编写原生接收端（不依赖 Python），只需按照以下二进制规范对接 Windows 命名管道即可。

### 1. 传输层与动态管道名称派生

- **传输机制**：Windows 本地命名管道（字节流模式 `PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT`，异步 Overlapped I/O）。
- **首实例独占与单会话串行服务**：主程序创建首个管道句柄时启用 `FILE_FLAG_FIRST_PIPE_INSTANCE` 防止同名管道抢占，设置 `nMaxInstances = 4` 支持断线无缝预建新句柄交接，工作线程严格串行服务单个活跃加密会话，且 DACL 仅授予当前 Windows 登录用户 SID 访问权限（拒绝远程 SMB 客户端 `PIPE_REJECT_REMOTE_CLIENTS`）。
- **动态管道名称派生公式**：
  当管道名称设为默认的 `"auto"` 时，由 32 字节（64 位 HEX）配对密钥 `psk` 通过 SHA-256 确定性派生：
  ```text
  pipe_name = "ugp1_" + LowerHex(SHA256("UGP1-PIPE-DERIVE-V2:" || psk))[0 : 20]
  完整管道路径 = "\\.\pipe\" + pipe_name
  ```

### 2. 通用 9 字节定长帧头 (Frame Header)

管道上的所有握手包、数据包、心跳包均采用统一的 **9 字节定长头部 + 变长载荷**：

| 字节偏移 | 长度 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `0..3` | 4 Bytes | ASCII | 固定魔数 `"UGP1"` (`0x55 0x47 0x50 0x31`) |
| `4` | 1 Byte | `uint8` | 消息类型 `msg_type`：<br>• `0x01`：`MSG_SERVER_HELLO`<br>• `0x02`：`MSG_CLIENT_AUTH`<br>• `0x03`：`MSG_SERVER_FINISH`<br>• `0x10`：`MSG_ENCRYPTED_DATA`（业务数据帧）<br>• `0x11`：`MSG_HEARTBEAT`（加密心跳保活帧） |
| `5..8` | 4 Bytes | `uint32 LE` | 后续载荷字节长度 `payload_len`（小端序无符号 32 位整数，最大 `16384`） |

### 3. 三步双向认证与密钥协商握手 (X25519 + PSK HMAC + HKDF-SHA256)

客户端连入管道后，必须在 `2500 ms` 内完成以下三步握手：

1. **Step 1 — 服务端发送 `MSG_SERVER_HELLO (0x01)`（80 字节载荷）**：
   - `s_pub` (32B)：服务端临时生成的 X25519 公钥
   - `s_nonce` (16B)：服务端随机盐值
   - `s_mac` (32B)：`HMAC-SHA256(psk, "UGP1-S-HELLO" || s_pub || s_nonce)`
   - *客户端校验 `s_mac`，若不匹配立即断开（防止伪造服务端）。*

2. **Step 2 — 客户端回复 `MSG_CLIENT_AUTH (0x02)`（80 字节载荷）**：
   - 客户端生成临时 X25519 密钥对 `(c_priv, c_pub)` 与 16 字节随机数 `c_nonce`。
   - `c_mac` (32B)：`HMAC-SHA256(psk, "UGP1-C-AUTH" || s_pub || s_nonce || c_pub || c_nonce)`
   - 客户端发送 `c_pub (32B) || c_nonce (16B) || c_mac (32B)`。

3. **Step 3 — 会话密钥派生与 `MSG_SERVER_FINISH (0x03)`（32 字节载荷）**：
   - 双方计算 X25519 共享密钥：`shared_secret = X25519(my_priv, peer_pub)`（32 字节）。
   - 双方使用 **RFC 5869 HKDF-SHA256** 派生 68 字节会话密钥块 `key_material`：
     - `salt` = `s_nonce || c_nonce`（32 字节）
     - `info` = `"UGP1-SESSION-KEYS" || HMAC-SHA256(psk, "UGP1-PSK-BIND")`（49 字节）
     - `ikm` = `shared_secret`（32 字节）
     - 输出 68 字节切片：
       - `s2c_key` = `key_material[0 : 32]`（32B，AES-256-GCM 会话密钥）
       - `s2c_iv_salt` = `key_material[32 : 36]`（4B，GCM Nonce 前缀盐）
       - `confirm_key` = `key_material[36 : 68]`（32B，握手确认 HMAC 密钥）
   - 服务端发送 `MSG_SERVER_FINISH (0x03)`，载荷为 32 字节 `HMAC-SHA256(confirm_key, "UGP1-READY" || s_pub || c_pub)`。
   - 客户端校验该 `finish_mac` 通过后，握手完成，进入加密数据帧读取循环。

### 4. AES-256-GCM 加密数据帧格式 (`0x10` / `0x11`)

握手完成后，服务端发送的所有业务数据帧（`0x10`）和心跳帧（`0x11`）载荷格式如下：

| 载荷偏移 | 长度 | 说明 |
| :--- | :--- | :--- |
| `0..7` | 8 Bytes | `seq_id`（`uint64 LE` 小端序帧序号，从 `1` 开始严格递增） |
| `8..N-16` | 变长 | AES-256-GCM 密文（对应 UTF-8 JSON 明文） |
| `N-16..N` | 16 Bytes | AES-256-GCM 认证标签 (`Auth Tag`) |

- **12 字节 GCM Nonce 构造**：`nonce = s2c_iv_salt (4B) || uint64_le(seq_id) (8B)`
- **13 字节附加认证数据 (AAD)**：`aad = "UGP1" (4B) || uint8(msg_type) (1B) || uint64_le(seq_id) (8B)`
- **防重放规则**：接收端维护 `last_seq_id`（初始为 `0`），若收到的 `seq_id <= last_seq_id` 或 GCM Tag 校验失败，必须立即丢弃并断开重连。
