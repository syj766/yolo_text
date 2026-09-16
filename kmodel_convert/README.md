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

## 来源（重要）
- **`to_kmodel.py`**：嘉楠官方 `test_yolov8` 工具包（`https://download.kendryte.com/developer/k230/yolo_files/`），取自其中 **`detect/to_kmodel.py`**，非自写。
- **`nncase_kpu-2.11.0-...win_amd64.whl`**（在根 `installers/`）：GitHub Releases `kendryte/nncase` tag `v2.11.0` 手动下载。
  **原因**：`pip install nncase-kpu==2.11.0` 在 Windows 装不了（pip 源只有 Linux 包），须下 Windows 专用 whl 后 `pip install <该文件>` 本地安装。

## 改动明细（对照官方原版，共 3 处）
> 已与 2026-03-16 版 `test_yolov8.zip` 的 `detect/to_kmodel.py` 逐行比对核实。

**① `--dataset` 默认路径**
```diff
- parser.add_argument("--dataset", type=str, default="../calibration_data", ...)
+ parser.add_argument("--dataset", type=str, default="./calib", ...)
```

**② 量化校准图片数量**
```diff
- ptq_options.samples_count = 5
+ ptq_options.samples_count = 100
```

**③ dtype 映射适配新版 onnx API**
```diff
+ from onnx.helper import tensor_dtype_to_np_dtype          # 新增 import
- input_dict['dtype'] = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type.elem_type]
+ input_dict['dtype'] = tensor_dtype_to_np_dtype(onnx_type.elem_type)
```

其余仅为 `import` 顺序、注释的无害重排，功能不变。两处来源均为嘉楠官方（kendryte）：官网工具包 + GitHub 发布页。