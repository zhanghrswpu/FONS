
# FONS: Frequency-Optimized Noise Sparsification

> **Abstract:** *Decision-based adversarial attacks are a type of highly constrained black-box attack.
They rely solely on the target model's final predicted label, creating adversarial examples using an efficient query-response cycle.
Existing methods, constrained by a limited query budget, face the inherent difficulty of performing gradient estimation or executing complex search strategies using only binary feedback. 
Furthermore, they typically generate perturbations laden with redundant noise, which not only reduces stealth but also necessitates a large query budget for refinement.
In this paper, we propose Frequency-Optimized Noise Sparsification (FONS), an efficient random search attack method to address these challenges.
Our approach significantly improves decision-based attack efficiency through a two-stage framework. 
The first stage, Frequency-Optimized Initialization, quickly generates an adversarial example by injecting frequency-domain perturbations.
This provides a high-quality foundation for future optimization.
The second stage, Noise Sparsification, systematically compresses the perturbation. 
It consists of Global noise Compression,  which uses binary search to reduce overall noise magnitude, and Local Geometric Compression, which sparsifies the structure of noise across multiple geometric regions.
This two-step compression achieves rapid convergence within a limited query budget.
Extensive experiments demonstrate FONS's superior performance in decision-based black-box attacks, achieving high query efficiency while maintaining low perturbation.
The source code is publicly available at: [LINK](https://github.com/zhanghrswpu/FONS).*

<p align="center">
    <img src='./framework.png' width=900/>
</p>

## Requirements

- Python 3.7+
- PyTorch 1.8+
- torchvision
- scipy
- numpy
- matplotlib
- Pillow

## Usage

### 1. Single Image Attack

```bash
python run_attack.py \
  --mode single \
  --image_path path/to/image.jpg \
  --output_dir results/single \
  --dataset imagenet \  # or cifar10
  --model_type resnet50 \
  --epsilon 0.06 \
  --max_queries 1000 \
  --band_strategies low \
  --compress_factor 0.2
```

### 2. Batch Evaluation

#### Option A: Standard ImageFolder Structure
```bash
python run_attack.py \
  --mode batch \
  --dataset imagenet \
  --data_root /path/to/imagenet \
  --output_dir results/batch \
  --num_samples 50 \
  --model_type resnet50 \
  --epsilon 0.06 \
  --max_queries 1000 \
  --band_strategies low \
  --compress_factor 0.2
```

#### Option B: Raw ImageNet Files
```bash
python run_attack.py \
  --mode batch \
  --dataset imagenet \
  --val_path /path/to/ILSVRC2012_img_val.tar \
  --devkit_path /path/to/ILSVRC2012_devkit_t12.tar \
  --output_dir results/batch \
  --num_samples 50 \
  --model_type resnet50 \
  --epsilon 0.06 \
  --max_queries 1000 \
  --band_strategies low \
  --compress_factor 0.2
```

#### Option C: CIFAR-10
```bash
python run_attack.py \
  --mode batch \
  --dataset cifar10 \
  --data_root ./cifar_data \
  --output_dir results/batch \
  --num_samples 100 \
  --model_type cifar10_custom \
  --weights_path custom_net_weights.pth \
  --epsilon 0.05 \
  --max_queries 500 \
  --band_strategies low \
  --compress_factor 0.2
```

### Command Line Arguments

| Argument | Description | Default               | Options |
|----------|-------------|-----------------------|---------|
| `--mode` | Attack mode | `single`              | `single`, `batch` |
| `--dataset` | Dataset name | `imagenet`            | `imagenet`, `cifar10` |
| `--image_path` | Input image path (for single mode) | `None`                | Path to image file |
| `--output_dir` | Results directory | `results`             | Any valid path |
| `--data_root` | Dataset root directory | `./data`              | Path to dataset |
| `--val_path` | ImageNet validation data path (raw) | `None`                | Path to val tar/dir |
| `--devkit_path` | ImageNet devkit path (raw) | `None`                | Path to devkit tar/dir |
| `--num_samples` | Number of test samples | `10`                  | Integer > 0 |
| `--batch_size` | Batch size for evaluation | `1`                   | Integer > 0 |
| `--model_type` | Model architecture to attack | `resnet50`            | `resnet50`, `resnet101`, `densenet121`, `vgg16`, `cifar10_custom` |
| `--weights_path` | Path to custom model weights | `None`                | Path to .pth file |
| `--max_queries` | Maximum number of queries | `1000`                | Integer > 0 |
| `--epsilon` | Perturbation magnitude limit | `0.06`                | Float > 0 |
| `--label_path` | Path to ImageNet class labels | `imagenet_labels.txt` | Path to label file |
| `--rmse_limit` | RMSE (Root Mean Square Error) limit for perturbation quality | `0.1`                 | Float >= 0 |
| `--band_strategies` | Stage 1 frequency band selection strategy | `low`                 | `mid`, `low` |
| `--compress_factor` | Stage 3 noise compression factor | `0.2`                 | Float between 0 and 1 |
| `--T_scale` | Maximum outer iterations in frequency-optimized initialization | `25`                  | Integer > 0 |
| `--T_attempt` | Maximum attempts per iteration in frequency-optimized initialization | `5`                   | Integer > 0 |
| `--k_down` | Scaling factor down coefficient for adjustment | `0.8`                 | Float between 0 and 1 |
| `--k_up` | Scaling factor up coefficient for adjustment | `1.2`                 | Float > 1 |
## Dataset Preparation

### ImageNet - Standard Structure
```
data_root/
├── train/
│   ├── class1/
│   ├── class2/
│   └── ...
└── val/
    ├── class1/
    ├── class2/
    └── ...
```

Usage:
```bash
--data_root /path/to/data_root
```

### ImageNet - Raw Files
- ILSVRC2012_img_val.tar: Validation images
- ILSVRC2012_devkit_t12.tar: Development kit

Usage:
```bash
--val_path /path/to/ILSVRC2012_img_val.tar
--devkit_path /path/to/ILSVRC2012_devkit_t12.tar
```

### CIFAR-10
Automatically downloaded to `--data_root` if not present.

## Custom Models
To use custom models:
1. For CIFAR-10: Implement your model in `cifar10_models.py` and specify `--model_type cifar10_custom`
2. For other models: Modify `create_model` in `model_utils.py` to support your architecture

## Results
Results will be saved in the specified output directory, including:
- Original and adversarial images
- Perturbation visualization
- Performance metrics
- Attack reports

