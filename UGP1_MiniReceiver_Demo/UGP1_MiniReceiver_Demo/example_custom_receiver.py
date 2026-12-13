"""最小化自定义接收端接入示例 (约 45 行代码即可接入 UGP1 加密命名管道).

运行方式:
    python example_custom_receiver.py --token-hex <从网页端「安全加密对外输出」复制的64位配对密钥>
"""

import argparse
import time
from secure_ipc import MSG_ENCRYPTED_DATA, SecureIpcClient, derive_pipe_name


def main() -> None:
    parser = argparse.ArgumentParser(description="UGP1 自定义外部接收端最小示例")
    parser.add_argument("--token-hex", required=True, help="64位十六进制配对密钥")
    parser.add_argument("--pipe", default="auto", help="管道名 (默认 auto 自动根据密钥派生)")
    args = parser.parse_args()

    token_hex = args.token_hex.strip()
    # 1. 根据 64位 HEX 密钥自动派生动态管道名 (\\.\pipe\ugp1_<sha256[:20]>)
    pipe_name = derive_pipe_name(token_hex) if args.pipe == "auto" else args.pipe

    # 2. 建立 X25519 ECDHE + PSK HMAC 双向认证 + AES-256-GCM 加密连接
    client = SecureIpcClient(token_hex=token_hex, pipe_name=pipe_name)
    print(f"[*] 正在连接加密管道 \\\\.\\pipe\\{pipe_name} ...")
    client.connect(timeout_sec=2.5)
    print("[+] 双向认证通过，已建立 AES-256-GCM 加密会话！")

    last_click_id = -1
    try:
        while True:
            # 3. 阻塞读取下一帧解密后的消息 (自动过滤防重放 seq_id 并校验 GCM Tag)
            msg_type, data = client.read_frame(timeout_sec=1.5)
            if msg_type != MSG_ENCRYPTED_DATA:
                continue  # 忽略 0x11 心跳帧

            # 4. 读取核心业务字段 (Payload Schema v1)
            ver = int(data.get("v") or 1)
            seq_id = int(data.get("seq") or 0)
            sent_ns = int(data.get("perf_ns") or data.get("mono_ns") or 0)
            latency_ms = max(0.0, (time.perf_counter_ns() - sent_ns) / 1_000_000.0) if sent_ns > 0 else 0.0
            in_minigame = bool(data.get("in_minigame", False))
            game_type = data.get("game_type")       # "shapes" | "mushroom" | "none"
            # phase 取值:
            #   mushroom: "REVEAL" | "PREPARE" | "START" | "SHUFFLE" | "SELECT" | "RESULT"
            #   shapes:   "COUNTDOWN" | "ACTIVE" | "IDLE"
            phase = data.get("phase")
            action = data.get("action")             # "NONE" | "MOVE" | "CLICK"
            action_id = int(data.get("action_id") or 0)
            client_pt = data.get("client_point")    # 窗口客户区坐标 [cx, cy] 或 None
            screen_pt = data.get("screen_point")    # 桌面屏幕坐标 [sx, sy] 或 None

            if seq_id <= 1 or data.get("running") is False:
                last_click_id = -1

            if not in_minigame or action == "NONE":
                continue

            if action == "MOVE" and screen_pt:
                print(
                    f"[v{ver} seq={seq_id} lat={latency_ms:.2f}ms] [{game_type}/{phase}] "
                    f"移动指令 -> 屏幕坐标={screen_pt}, 客户区坐标={client_pt}"
                )
            elif action == "CLICK" and screen_pt:
                # 使用 action_id 去重，并在发送端重启捕获 (action_id 回退) 时自动复位
                if 0 < action_id < last_click_id:
                    last_click_id = -1
                if action_id != last_click_id:
                    last_click_id = action_id
                    print(
                        f"[v{ver} seq={seq_id} lat={latency_ms:.2f}ms] [{game_type}/{phase}] "
                        f"⚡ 点击指令 #{action_id} -> 屏幕坐标={screen_pt}, 槽位={data.get('slot')}"
                    )
    finally:
        client.close()


if __name__ == "__main__":
    main()
