# yolo_env（Python 虚拟环境目录）

本目录为**占位**，用于存放 YOLO 训练的 Python 虚拟环境。

虚拟环境体积大（约 1.2GB / 3.8 万个小文件），不适合提交到 Git 仓库，因此这里不放文件。需要时在项目根目录创建：

```powershell
# 方式一：命令行手动创建
python -m venv yolo_env

# 方式二：让 AI 助手帮忙创建（可一并安装依赖）
# 提示词示例："在项目根目录为 YOLO 训练创建 Python 虚拟环境 yolo_env，
#             并把 installers/ 下的离线 whl 安装进去。"
```

## 相关说明

- 环境隔离用，避免污染全局 Python。
- nncase（K230 模型转换依赖）的离线安装包放在 `../installers/`。
- 若已存在于本机，直接激活使用，无需重复创建。