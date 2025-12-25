# DiT Seg2Img: Mask-Conditioned Image Generation

基于Diffusion Transformer (DiT)的mask条件图像生成模型，专为单一场景过拟合优化。

## 特点

- **快速训练**: 使用自定义4x VAE在潜空间进行扩散，显著加快训练速度
- **高质量生成**: 基于DiT架构，具有优秀的图像生成质量
- **Cross-Attention条件注入**: 使用cross-attention融合condition信息，效果更好
- **Mask鲁棒性**: 内置mask边缘扰动增强，提高对mask变化的鲁棒性
- **多GPU支持**: 支持DDP分布式训练
- **快速数据加载**: 使用LMDB存储，提供高效的数据读取
- **WandB集成**: 完整的训练可视化支持

## 数据格式

- **image**: 目标完整图像 (H, W, 3), BGR, uint8
- **mask**: 布尔掩码 (H, W), bool
  - True/255: 可见区域（需要保留）
  - False/0: 需要生成的区域
- **condition**: `image * mask` (可见部分，其余为黑色)

## 项目结构

```
dit/
├── src/                     # 源代码
│   ├── data/               # 数据处理
│   │   ├── dataset.py      # PyTorch Dataset
│   │   ├── lmdb_storage.py # LMDB存储
│   │   └── augmentation.py # 数据增强
│   ├── models/             # 模型定义
│   │   ├── dit.py          # DiT模型 (含CrossAttention)
│   │   ├── vae.py          # LightweightVAE
│   │   └── ema.py          # EMA模型
│   ├── inference/          # 推理代码
│   │   └── inference.py    # 推理类
│   └── utils/              # 工具函数
│       └── helpers.py
├── train_vae.py             # VAE训练脚本 (阶段1)
├── train_dit.py             # DiT训练脚本 (阶段2)
├── prepare_data.py          # 数据准备脚本
├── configs/                 # Hydra配置文件
│   ├── config.yaml          # 主配置
│   ├── data/                # 数据配置
│   ├── model/               # 模型配置 (dit_small, dit_base)
│   └── training/            # 训练配置
└── requirements.txt         # 依赖
```

## 安装

```bash
# 安装依赖
pip install -r requirements.txt
```

## 数据准备

### 方式1: 从目录创建LMDB

```bash
# 准备数据目录结构:
# data/raw/
#   images/
#     001.png
#     002.png
#     ...
#   masks/
#     001.png  # 白色=可见区域，黑色=需要生成
#     002.png
#     ...

# 创建LMDB数据库
python prepare_data.py from-dirs \
    --image-dir data/raw/images \
    --mask-dir data/raw/masks \
    --output data/lmdb
```

### 方式2: 从相机/cv2图像保存

```python
import cv2
from src.data.lmdb_storage import save_cv2_to_lmdb

# 采集图像（BGR格式，uint8）和mask
images = []  # 目标图像列表
masks = []   # mask列表 (bool或uint8, 非零=可见)

# 假设从相机采集
for frame, mask in capture_data():
    images.append(frame)
    masks.append(mask)

# 保存到LMDB
save_cv2_to_lmdb("data/lmdb", images, masks)
```

### 验证数据

```bash
# 验证LMDB
python prepare_data.py verify --lmdb-path data/lmdb

# 查看样本
python prepare_data.py show --lmdb-path data/lmdb --index 0
```

## 训练

训练分为两个阶段：先训练VAE，再训练DiT。使用 [Hydra](https://hydra.cc/) 配置管理。

### 阶段1: 训练VAE

VAE用于将图像压缩到潜空间，推荐使用4x压缩的LightweightVAE。

```bash
# 基础训练 (必须指定data.data_dir)
python train_vae.py data.data_dir=data/lmdb

# 自定义参数
python train_vae.py data.data_dir=data/lmdb \
    training.epochs=100 \
    training.batch_size=16 \
    data.image_height=256 \
    data.image_width=320 \
    vae.latent_channels=8 \
    vae.latent_noise_std=0.1

# 多GPU训练
torchrun --nproc_per_node=4 train_vae.py data.data_dir=data/lmdb
```

VAE训练完成后，模型保存在 `outputs/vae/checkpoints/vae_model.pt`。

### 阶段2: 训练DiT

使用训练好的VAE进行扩散模型训练。

```bash
# 基础训练 (默认使用cross_attention)
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt

# 使用dit_base模型配置 (更大模型)
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
    model=dit_base

# 自定义参数
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
    training.epochs=1000 \
    training.batch_size=8 \
    model.hidden_size=384 \
    model.depth=12 \
    model.condition_type=cross_attention

# 使用concat模式 (旧方式)
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
    model.condition_type=concat

# 使用预训练SD VAE (不推荐用于过拟合场景)
python train_dit.py data.data_dir=data/lmdb \
    vae.type=pretrained

# 多GPU训练
torchrun --nproc_per_node=4 train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt
```

### 条件注入模式

DiT支持三种condition注入方式：

- **cross_attention** (推荐): 使用cross-attention融合condition，适合inpainting任务
- **concat**: 将condition与输入在channel维度拼接
- **add**: 将condition投影后与输入相加

### 恢复训练

```bash
# 恢复VAE训练
python train_vae.py data.data_dir=data/lmdb \
    training.resume=outputs/vae/checkpoints/epoch_50.pt

# 恢复DiT训练
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
    training.resume=outputs/dit/checkpoints/epoch_200.pt
```

### 常用配置选项

```bash
# 调整分辨率（更低分辨率=更快训练）
python train_dit.py data.data_dir=data/lmdb \
    vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
    data.image_height=128 \
    data.image_width=160

# 调整batch size
python train_dit.py ... training.batch_size=16

# 调整学习率
python train_dit.py ... training.lr=2e-4

# 使用混合精度
python train_dit.py ... hardware.mixed_precision=true

# 禁用WandB
python train_dit.py ... wandb.enabled=false
```

### 配置文件结构

可以通过修改 `configs/` 目录下的YAML文件来设置默认参数：

- `configs/config.yaml`: 主配置，包含VAE、WandB、hardware设置
- `configs/data/default.yaml`: 数据配置（图像尺寸、数据增强）
- `configs/model/dit_small.yaml`: 小模型配置（推荐用于过拟合）
- `configs/model/dit_base.yaml`: 基础模型配置（更大容量）
- `configs/training/default.yaml`: 训练参数（epochs、lr、scheduler）

## 推理

### 单张图像生成

```bash
python -m src.inference.inference \
    --dit-checkpoint outputs/dit/checkpoints/best.pt \
    --vae-checkpoint outputs/vae/checkpoints/vae_model.pt \
    --image input.png \
    --mask mask.png \
    --output generated.png
```

### Python API

```python
from src.inference import Seg2ImgInference
import cv2
import numpy as np

# 加载模型
inference = Seg2ImgInference(
    dit_checkpoint="outputs/dit/checkpoints/best.pt",
    vae_checkpoint="outputs/vae/checkpoints/vae_model.pt",
    device="cuda",
    use_ema=True,
)

# 从文件生成 (image + mask)
result = inference.generate("image.png", "mask.png", num_inference_steps=50)
cv2.imwrite("output.png", result)

# 从cv2图像生成
image = cv2.imread("image.png")
mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE) > 127  # 转为bool
result = inference.generate(image, mask, seed=42)

# 如果已有condition (image * mask)
condition = cv2.imread("condition.png")  # 已经是masked图像
result = inference.generate_from_condition(condition, seed=42)

# 指定输出分辨率
result = inference.generate(image, mask, output_size=(480, 640))
```

## Mask增强

为了提高模型对mask变化的鲁棒性，训练时会对mask边缘进行小幅度扰动：

- **边缘扰动**: 在mask边界添加小幅度噪声位移
- 参数可在 `train_dit.py` 中的 `data_config` 调整

## WandB监控

训练过程中会自动记录：
- 训练/验证损失
- 学习率
- 生成样本对比图

使用 `wandb.enabled=false` 参数禁用WandB日志。

## 性能优化建议

### 加快训练速度

1. **降低分辨率**: 使用128x160而不是256x320
   ```bash
   python train_dit.py ... data.image_height=128 data.image_width=160
   ```

2. **增加batch size**: 在显存允许的情况下
   ```bash
   python train_dit.py ... training.batch_size=16
   ```

3. **使用更多GPU**: 分布式训练
   ```bash
   torchrun --nproc_per_node=4 train_dit.py ...
   ```

4. **使用混合精度**:
   ```bash
   python train_dit.py ... hardware.mixed_precision=true
   ```

### 提高生成质量

1. **使用更多推理步数**: 默认50步，可增加到100步
2. **使用EMA模型**: 默认已启用
3. **增加训练轮数**: 对于过拟合场景，更多训练通常更好
4. **使用cross_attention模式**: 相比concat效果更好

## 技术细节

### 模型架构

- **VAE**: 自定义LightweightVAE，4x空间压缩，8通道潜空间
- **DiT**: Transformer-based扩散模型
  - 默认: 384 hidden, 12 layers, 6 heads
  - Cross-attention用于condition注入
- **条件注入**: Cross-attention (推荐) 或 Concat

### 扩散过程

- **训练**: DDPM噪声调度，1000步
- **推理**: DDIM采样，默认50步
- **预测**: epsilon预测

### 数据格式

- **LMDB存储**: JPEG压缩图像 + PNG压缩mask
- **image**: 目标完整图像 (H, W, 3)
- **mask**: 布尔掩码 (H, W), True=可见区域
- **condition**: image * mask (训练时自动生成)
- **归一化**: [-1, 1]范围
- **颜色空间**: RGB (内部) / BGR (cv2接口)

## 常见问题

### Q: 训练速度太慢怎么办？

1. 降低分辨率到128x160
2. 增加batch size
3. 使用更多GPU
4. 使用混合精度训练
5. 确保使用LMDB而不是直接读取文件

### Q: 生成质量不好怎么办？

1. 增加训练轮数
2. 检查mask是否正确（True=可见区域）
3. 尝试调整学习率
4. 确保使用cross_attention模式

### Q: 推理时mask变化导致生成不稳定？

1. 确保训练时启用了mask边缘扰动增强
2. 调整edge_perturbation参数
3. 考虑对mask进行预处理（如形态学操作平滑边缘）

## License

MIT
