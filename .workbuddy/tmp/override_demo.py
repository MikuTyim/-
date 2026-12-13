"""演示小游戏高优接管：发 start -> 持续 heartbeat/move_px -> 到时发 end。"""
import json
import socket
import sys
import time

HOST, PORT = "127.0.0.1", 25031
HOLD_S = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0

s = socket.create_connection((HOST, PORT), timeout=3.0)
f = s.makefile("rwb")


def send(obj):
    f.write((json.dumps(obj) + "\n").encode())
    f.flush()


def recv():
    line = f.readline()
    if not line:
        return None
    return json.loads(line.decode())


send({"id": 1, "op": "start", "game_type": "ox_quiz", "phase": "答题中", "ttl_ms": 30000})
print("start ->", recv(), flush=True)

t0 = time.monotonic()
seq = 0
while time.monotonic() - t0 < HOLD_S:
    seq += 1
    # 60Hz noreply 移动：零回包快路径
    send({"op": "move_px", "dx": 3, "dy": -1, "noreply": True})
    if seq % 60 == 0:
        send({"id": 100 + seq, "op": "heartbeat"})
        print("hb ->", recv(), flush=True)
    time.sleep(1 / 60)

send({"id": 999, "op": "end"})
print("end ->", recv(), flush=True)
print("moves_sent =", seq, flush=True)
s.close()
