# geo 目标检测：数据标注 → YOLO 训练 → K230 部署

基于手机拍照采集的原始图片，经过标注、训练、模型转换，最终部署到 **CanMV K230** 的完整流水线工程。

```
原始图片 → X-AnyLabeling 标注 → geo_dataset 喂 YOLO 训练 → 权重转 ONNX
        → to_kmodel.py int8 量化 → .kmodel 部署到 K230
```

## 目录结构

```
project/
├── geo_photoes/                  ← 标注工作区（原始数据 + 标注工程）
│   ├── images/                   ← 标注源图（只增不减，永不清理）—— jpg + json
│   ├── images_backup/            ← 手动保险备份（标注后复制）
│   ├── x-anylabeling-exif-backup/← 软件自动备份（标注前原图）—— 仅 jpg
│   ├── classes.txt               ← 类别定义，跟着数据集走
│   └── yolo_export/              ← 导出成果（txt + 导出时复制的 jpg）
│
├── geo_dataset/                  ← 真正给 YOLO 训练用的数据集
│   ├── images/train|val/         ← 训练 / 验证集图片
│   ├── labels/train|val/         ← 训练 / 验证集标注 txt
│   └── dataset.yaml              ← YOLO 训练配置文件
│
├── runs/                         ← YOLO 训练输出目录（自动生成）
│   ├── detect/                   ← 推理预测结果
│   └── train/                    ← 训练日志、权重、曲线图、评估指标
│
├── kmodel_convert/               ← ONNX → Kmodel 模型转换工程（适配 K230）
│   ├── calib/                    ← 量化校准图片集（int8 量化用）
│   ├── best.onnx                 ← YOLO 导出的 onnx 中间模型
│   ├── ptq_0.kmodel / ptq_3.kmodel ← PTQ 量化模型输出
│   └── to_kmodel.py              ← 转换 & 量化脚本
│
├── installers/                   ← 离线 whl 安装包
│   └── nncase_kpu-2.11.0-py2.py3-none-win_amd64.whl
│
└── yolo_env/                     ← Python 虚拟环境目录（详见下方说明）
```

## 说明

- **`yolo_env/` 为占位目录**。Python 虚拟环境体积大（约 1.2GB / 3.8 万个小文件），不适合直接入库，因此这里不放文件。需要时在本地创建：
  ```powershell
  python -m venv yolo_env
  # 或直接让 AI 助手帮忙创建并安装依赖
  ```
  nncase 离线安装包已放在 `installers/` 中。

- `runs/` 与 `kmodel_convert/` 中的 `.onnx` / `.kmodel` / 权重为**训练后的产物**，可按需删省，必要时用脚本重新生成。

- 固件/系统镜像等大体积文件不在此仓库（见 `k230-canmv-firmware` 仓库的说明）。