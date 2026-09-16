# K230 模型转换说明（kmodel_convert）

把 YOLO 训练出的 **ONNX 转成 K230 能跑的量化 `.kmodel`**。

链路：`best.pt → (.onnx) → onnxsim 简化 → 100 张图 PTQ 量化 → nncase 编译(k230) → .kmodel`

## 文件
| 文件 | 作用 |
|------|------|
| `best.onnx` | YOLO 导出的中间模型（输入） |
| `ptq_0.kmodel` / `ptq_3.kmodel` | 之前量化输出成果（`--ptq_option 0 / 3`） |
| `to_kmodel.py` | 转换 + 量化脚本 |
| `calib/` | 量化校准图片，**需 ≥100 张**，尽量覆盖真实部署场景 |

## 用法
```bash
python to_kmodel.py --model best.onnx --dataset ./calib
```
常用（本项目经实践确认的部署命令）：
```bash
python to_kmodel.py --model best.onnx --dataset calib --input_width 320 --input_height 320 --ptq_option 3
```
可选参数：
- `--input_width / --input_height`：默认 320，自动向上取整到 32 的倍数，**须与训练输入一致**
- `--ptq_option`：0~5，**本项目常用 3（Kld + uint8）**；0（NoClip+uint8）默认。1~2 试 int16
- `--target`：默认 `k230`

## 关键点
- 输入 `NCHW [1,3,H,W]`，`uint8`，`range [0,1]`，`mean/std = 0/1`（不做归一化）；`swapRB=False`（RGB 格式，不改）
- 量化会读 `calib/` 取 `100` 张图，**不足 100 张会报 `calibration images not enough`**
- 输出 = 模型名改名 `.kmodel`（如 `best.onnx` → `best.kmodel`）

## 来源（重要）
- **`to_kmodel.py`**：嘉楠官方 `test_yolov8` 工具包（`https://download.kendryte.com/developer/k230/yolo_files/`），取自其中 **`detect/to_kmodel.py`**，非自写。
- **`nncase_kpu-2.11.0-...win_amd64.whl`**（在根 `installers/`）：GitHub Releases `https://github.com/kendryte/nncase/releases/tag/v2.11.0` 手动下载。
  **原因**：`pip install nncase-kpu==2.11.0` 在 Windows 装不了（pip 源只有 Linux 包），须下 Windows 专用 whl 后 `pip install <该文件>` 本地安装。

## 改动明细与原因（对照官方原版文件，共 4 处代码差异）
> 已与 2026-03-16 版 `test_yolov8.zip` 的 `detect/to_kmodel.py` 逐行比对核实。
> 此 4 处差异按笔记分**两次修改**完成：
> - **第一次**：改 `to_kmodel.py` 两处 —— ① 把校准图目录参数 `--dataset` 的默认值 `../calibration_data` 改成 `./calib`（对齐本项目自己的 `calib/` 文件夹）；④ 把量化校准用的图片数量 `samples_count` 从 5 改成 100。
> - **第二次**：因为装的是最新版 onnx、它的 API 变了，官方脚本原来那句取数据类型的写法报错，于是再改两处 —— ② 文件顶部加一行代码 `from onnx.helper import tensor_dtype_to_np_dtype`；③ 把原来用 `onnx.mapping...` 拿数据类型的旧写法，换成新的 `tensor_dtype_to_np_dtype(...)`。
> - **补充（这次改动是不是交给 AI 的）**：笔记里没有"把报错+py 文件丢给 AI"这类原话；但开头有一条诉求「问 ai：定位并整理 CanMV K230 v1.8（nncase 2.11.0）官方提供的 ONNX→KModel 脚本和命令，然后根据我的 best.onnx（YOLOv8 320×320）改成可以直接运行的版本」，随后逐条粘贴了改后代码，并记下结论「改完后会自动补全」「这个代码会自动补全，挺方便的」。所以确切过程是：由 AI 定位并给出改法，你再把结果落到 to_kmodel.py 并验证。

**差异 ① — 新增 import**
```diff
 import onnxsim
 import onnx
+from onnx.helper import tensor_dtype_to_np_dtype
```

**差异 ② — dtype 映射适配新版 onnx API**
```diff
- input_dict['dtype'] = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type.elem_type]
+ input_dict['dtype'] = tensor_dtype_to_np_dtype(onnx_type.elem_type)
```
- **为什么**：官方脚本按 onnx 1.15~1.18 编写，用了 `onnx.mapping`；该接口自 1.14 起弃用、**1.19 正式移除**，`pip install onnx` 默认装到 1.22.0 导致脚本崩溃。因 Python 3.13 无法退回旧版 onnx，故改用新接口 `onnx.helper.tensor_dtype_to_np_dtype`。

**差异 ③ — 默认校准数据集路径**
```diff
- parser.add_argument("--dataset", type=str, default="../calibration_data", ...)
+ parser.add_argument("--dataset", type=str, default="./calib", ...)
```
- **为什么**：对齐本项目目录结构，把校准图统一放在 `kmodel_convert/calib/`，运行无需再传 `--dataset`。

**差异 ④ — 量化校准样本数**
```diff
- ptq_options.samples_count = 5
+ ptq_options.samples_count = 100
```
- **为什么**：官方默认 `5` 张是最小演示值；本项目用 100 张让 nncase 统计分析各层激活值分布时更稳，量化误差更小（尤其用 Kld 分位数校准，样本太少易把数值范围估偏）。前提：`calib/` 里需 **≥100 张**有代表性的真实图片。

其余仅为 `import` 顺序、注释的无害重排，功能不变。两处来源均为嘉楠官方（kendryte）：官网工具包 + GitHub 发布页。