# models/

YOLO 推理权重目录（**本目录不随交付携带权重文件**）。

## 期望文件

| 文件 | 用途 | 对应配置 |
| --- | --- | --- |
| `monster_yolo.onnx` | 怪物 / 掉落 / 角色姿态检测 | `config/bot_config.json` → `vision.weights_path` |

## 类别顺序（必须与训练时一致）

```
0 mob        1 dying      2 drop
3 player_L   4 player_C   5 player_R
```

## 无权重时会发生什么

`vision.allow_missing_weights = true`（默认）时，引擎**不会**尝试加载推理后端，
只记录一条诊断：

```
[WARN] [vision] 权重缺失（monster_yolo.onnx），跳过 YOLO 推理；
       采集/地图识别/小地图定位/网页单键测试不受影响
```

此时 `--readonly` 只读体检、采集帧率核对、`MapTitleReader` 地图识别、
小地图 `(wx, wy)` 定位、网页单键测试全部照常可用，只有「怪物检测 / 朝向分类 /
自动战斗」不可用。

把权重放进来后无需改配置，重启即自动启用视觉；若权重路径不同，用
`run_bot.py --weights <path>` 或直接改 `vision.weights_path`。
