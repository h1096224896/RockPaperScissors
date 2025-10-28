## 石头剪刀布图像分类（PyTorch + MPS）

### 环境
- Python 3.10+
- Apple Silicon / Intel Mac（支持 MPS 的 PyTorch 已安装）

安装依赖：

```bash
pip install -r requirements.txt
```

注意：若已全局安装 PyTorch，可忽略 `torch/torchvision` 的重复安装。

### 数据集结构

项目根目录下：

```
dataset/
  train/
    rock/ *.png
    paper/ *.png
    scissors/ *.png
  test/
    rock/ *.png
    paper/ *.png
    scissors/ *.png
```

### 训练

```bash
python train.py --project_root . --image_size 224 --batch_size 64 --epochs 15 --lr 1e-3
```

输出：
- `checkpoints/best_model.pt`（最佳模型权重，仅 `state_dict`）
- `checkpoints/last_model.pt`（含优化器信息的最近一次权重）
- `checkpoints/class_to_idx.json`（类别映射，推理使用）

### 单张图片推理

```bash
python infer.py --project_root . --image /绝对路径/图片.png --image_size 224 --weights checkpoints/best_model.pt
```

### 带UI的验证程序（图片与摄像头）

```bash
python app_ui.py --project_root . --image_size 224 --camera_index 0 --weights checkpoints/best_model.pt
```

UI操作：
- 按 `i`：在终端输入要识别图片的绝对路径
- 按 `c`：开启/关闭摄像头实时推理
- 按 `q`：退出

### 提示
- 首次打开摄像头若失败，可尝试更换 `--camera_index`（常见为 0 或 1）。
- 若使用 MPS 训练速度仍慢，可减小 `--image_size`、`--batch_size` 或降低网络规模。
- 如果你希望换用更强的骨干（如 ResNet18），我可以进一步帮你替换并微调训练脚本。

### 双模式运行（无参数 = 使用内置配置）
- 直接运行脚本（无参数）将使用脚本内的 `INTERNAL_CONFIG`：

```bash
# 使用内置配置（训练/推理/UI）
python train.py
python infer.py
python app_ui.py
```

- 若提供命令行参数，则以参数为准覆盖内置配置：

```bash
python train.py --project_root . --image_size 224 --batch_size 64 --epochs 20
python infer.py --image /path/to/img.png --weights checkpoints/best_model.pt
python app_ui.py --camera_index 1
```


