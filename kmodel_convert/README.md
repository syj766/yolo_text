# K230 模型转换说明（kmodel_convert）

把 YOLO 训练出的 **ONNX 转成 K230 能跑的量化 `.kmodel`**。

链路：`best.pt → (.onnx) → onnxsim 简化 → 100 张图 PTQ 量化 → nncase 编译(k230) → .kmodel`

## 文件
| 文件 | 作用 |
|------|------|
| `best.onnx` | YOLO 导出的中间模型（输入） |
| `ptq_0.kmodel` / `ptq_3.kmodel` | 之前量化输出成果 |
| `to_kmodel.py` | 转换 + 量化脚本 |
| `calib/` | 量化校准图片，**需 ≥100 张**，尽量覆盖真实部署场景 |

## 用法
```bash
python to_kmodel.py --model best.onnx --dataset ./calib
```
可选参数：
- `--input_width / --input_height`：默认 320，自动向上取整到 32 的倍数，**须与训练输入一致**
- `--ptq_option`：0~5，默认 0（NoClip + uint8 权重/数据）；1~2 试 int16，3~5 试 Kld 校准
- `--target`：默认 `k230`

## 关键点
- 输入 `NCHW [1,3,H,W]`，`uint8`，`range [0,1]`，`mean/std = 0/1`（不做归一化）
- 量化会读 `calib/` 取 `100` 张图，**不足 100 张会报 `calibration images not enough`**
- 输出 = 模型名改名 `.kmodel`（如 `best.onnx` → `best.kmodel`）