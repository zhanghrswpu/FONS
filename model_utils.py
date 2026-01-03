import os
import tarfile
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from torch import nn
from torchvision import datasets
from scipy import io
import matplotlib.pyplot as plt
from PIL import Image

DATASET_CONFIG = {
    'imagenet': {
        'num_classes': 1000,
        'input_size': 224,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
        'classes': None  # Will be loaded from file
    },
    'cifar10': {
        'num_classes': 10,
        'input_size': 32,
        'mean': [0.5, 0.5, 0.5],
        'std': [0.5, 0.5, 0.5],
        'classes': ('plane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
    }
}



def create_model(model_type='resnet50', dataset='imagenet', weights_path=None):
    """Create model with pretrained weights or custom weights"""
    # CIFAR-10 model
    if model_type == 'cifar10_custom':
        from cifar10_models import create_cifar10_model
        return create_cifar10_model(weights_path)

    # Standard ImageNet models
    model_weights = {
        'resnet50': models.ResNet50_Weights.IMAGENET1K_V2,
        'resnet101': models.ResNet101_Weights.IMAGENET1K_V2,
        'densenet121': models.DenseNet121_Weights.IMAGENET1K_V1,
        'vgg16': models.VGG16_Weights.IMAGENET1K_V1
    }

    if model_type not in model_weights:
        raise ValueError(f"Unsupported model type: {model_type}")

    model = getattr(models, model_type)(weights=model_weights[model_type])

    # For CIFAR-10, modify final layer
    if dataset == 'cifar10':
        if 'resnet' in model_type:
            model.fc = nn.Linear(model.fc.in_features, 10)
        elif 'densenet' in model_type:
            model.classifier = nn.Linear(model.classifier.in_features, 10)
        elif 'vgg' in model_type:
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)

        # Load custom weights if provided
        if weights_path:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)

    model.eval()
    return model


def load_labels(dataset_name, label_path='imagenet_labels.txt'):
    """Load class labels for dataset"""
    if dataset_name == 'cifar10':
        return DATASET_CONFIG['cifar10']['classes']

    # Default to ImageNet labels
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file not found: {label_path}")

    with open(label_path, 'r') as f:
        classes = [line.strip() for line in f.readlines()]

    return classes


def get_transform(dataset_name):
    """Get appropriate transform for dataset"""
    config = DATASET_CONFIG[dataset_name]
    return transforms.Compose([
        transforms.Resize(config['input_size']),
        transforms.CenterCrop(config['input_size']),
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std'])
    ])


def load_imagenet_from_folder(data_root, is_val=True):
    """Load ImageNet from standard folder structure"""
    folder = 'val' if is_val else 'train'
    data_path = os.path.join(data_root, folder)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"ImageNet folder not found: {data_path}")

    transform = get_transform('imagenet')
    return datasets.ImageFolder(data_path, transform=transform)


def load_imagenet_subset(subset_path, num_samples=None):
    """
    Load an ImageNet subset.

    Args:
        subset_path: Path to the subset directory.
        num_samples: Number of samples to load (None for all).

    Returns:
        Dataset object containing the ImageNet subset.
    """
    from torchvision import datasets, transforms
    import torch
    from torchvision import transforms

    val_dir = subset_path
    # Define ImageNet preprocessing pipeline
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Create dataset
    dataset = datasets.ImageFolder(val_dir, transform=transform)
    seed = 42
    # Limit number of samples if specified
    if num_samples:
        # Use fixed-seed random permutation for reproducibility
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=generator)[:num_samples]
        dataset = torch.utils.data.Subset(dataset, indices)

    return dataset



def load_imagenet_raw(val_path, devkit_path):
    """Load raw ImageNet validation set with devkit"""
    # Unpack devkit if needed
    if devkit_path.endswith(('.tar', '.tar.gz')):
        devkit_dir = devkit_path.replace('.tar', '').replace('.gz', '')
        if not os.path.exists(devkit_dir):
            with tarfile.open(devkit_path) as tar:
                tar.extractall(path=devkit_dir)
    else:
        devkit_dir = devkit_path

    # Unpack validation set if needed
    if val_path.endswith('.tar'):
        val_dir = val_path.replace('.tar', '')
        if not os.path.exists(val_dir):
            with tarfile.open(val_path) as tar:
                tar.extractall(path=val_dir)
        organize_imagenet_val(val_dir, devkit_dir)
    else:
        val_dir = val_path
        # Check if organization is needed
        if not any(os.path.isdir(os.path.join(val_dir, d)) for d in os.listdir(val_dir)):
            organize_imagenet_val(val_dir, devkit_dir)

    # Create dataset
    transform = get_transform('imagenet')
    return datasets.ImageFolder(val_dir, transform=transform)


def organize_imagenet_val(val_dir, devkit_dir):
    """Organize ImageNet validation set directory structure"""
    # Load metadata
    meta_path = os.path.join(devkit_dir, 'data', 'meta.mat')
    synset = io.loadmat(meta_path)['synsets']

    # Load validation labels
    label_path = os.path.join(devkit_dir, 'data', 'ILSVRC2012_validation_ground_truth.txt')
    with open(label_path) as f:
        labels = [int(line.strip()) for line in f.readlines()]

    # Create class directories
    for i in range(1, 1001):
        wnid = synset[i - 1][0][1][0]
        class_dir = os.path.join(val_dir, wnid)
        os.makedirs(class_dir, exist_ok=True)

    # Move images to appropriate directories
    for filename in os.listdir(val_dir):
        if filename.startswith('ILSVRC2012_val_') and filename.endswith('.JPEG'):
            file_path = os.path.join(val_dir, filename)
            if os.path.isfile(file_path):
                val_id = int(filename.split('_')[-1].split('.')[0])
                class_id = labels[val_id - 1]
                wnid = synset[class_id - 1][0][1][0]
                target_dir = os.path.join(val_dir, wnid)
                os.rename(file_path, os.path.join(target_dir, filename))


def load_cifar10(data_root=None, train=False):
    """Load CIFAR-10 dataset"""
    data_root = data_root or './data'
    transform = get_transform('cifar10')
    return datasets.CIFAR10(
        root=data_root,
        train=train,
        download=True,
        transform=transform
    )


def load_dataset(dataset_name, data_root=None, is_val=True, num_samples=None, **kwargs):
    """Universal dataset loader with flexible input options"""
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Handle ImageNet special cases
    if dataset_name == 'imagenet':
        # Option 1: Standard folder structure
        if 'val_path' not in kwargs and 'devkit_path' not in kwargs:
            return load_imagenet_from_folder(data_root, is_val)

        # Option 2: Raw files
        val_path = kwargs.get('val_path', '')
        devkit_path = kwargs.get('devkit_path', '')
        if not val_path or not devkit_path:
            raise ValueError("Both val_path and devkit_path required for raw ImageNet loading")

        dataset = load_imagenet_raw(val_path, devkit_path)

    # Handle CIFAR-10
    elif dataset_name == 'cifar10':
        dataset = load_cifar10(data_root, not is_val)

    # Subsample if needed
    if num_samples:
        indices = torch.randperm(len(dataset))[:num_samples]
        dataset = torch.utils.data.Subset(dataset, indices)

    return dataset


# Visualization and saving functions remain the same
# === Visualization and Saving ===
def visualize_attack(original, adversarial, orig_label, adv_label, classes):
    """Visualize attack results"""
    orig_img = denormalize(original, original.device).clamp(0, 1)
    adv_img = denormalize(adversarial, adversarial.device).clamp(0, 1)
    perturbation = (adv_img - orig_img).abs().sum(0).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(orig_img.permute(1, 2, 0).cpu().numpy())
    axes[0].set_title(f"Original: {classes[orig_label]}")
    axes[0].axis('off')

    # Adversarial image
    axes[1].imshow(adv_img.permute(1, 2, 0).cpu().numpy())
    axes[1].set_title(f"Adversarial: {classes[adv_label]}")
    axes[1].axis('off')

    # Perturbation heatmap
    im = axes[2].imshow(perturbation, cmap='hot')
    axes[2].set_title("Perturbation Magnitude")
    fig.colorbar(im, ax=axes[2])
    axes[2].axis('off')

    plt.tight_layout()
    return fig


def save_attack_results(original, adversarial, orig_label, adv_label,
                        classes, save_dir, filename_prefix="attack"):
    """Save attack results to files"""
    os.makedirs(save_dir, exist_ok=True)
    device = original.device

    # Save images
    orig_img = tensor_to_pil(original, device)
    orig_img.save(os.path.join(save_dir, f"{filename_prefix}_original.png"))

    adv_img = tensor_to_pil(adversarial, device)
    adv_img.save(os.path.join(save_dir, f"{filename_prefix}_adversarial.png"))

    # Save perturbation visualization
    orig_denorm = denormalize(original, device)
    adv_denorm = denormalize(adversarial, device)
    perturbation = (adv_denorm - orig_denorm).abs().sum(0).cpu().numpy()

    plt.figure(figsize=(8, 8))
    plt.imshow(perturbation, cmap='hot')
    plt.colorbar()
    plt.axis('off')
    plt.title("Perturbation Magnitude")
    plt.savefig(os.path.join(save_dir, f"{filename_prefix}_perturbation.png"),
                bbox_inches='tight')
    plt.close()

    # Save comparison figure
    fig = visualize_attack(original, adversarial, orig_label, adv_label, classes)
    fig.savefig(os.path.join(save_dir, f"{filename_prefix}_comparison.png"),
                bbox_inches='tight')
    plt.close(fig)

    # Save report
    report = f"Original label: {classes[orig_label]}\nAdversarial label: {classes[adv_label]}"
    with open(os.path.join(save_dir, f"{filename_prefix}_report.txt"), "w") as f:
        f.write(report)

    print(f"Attack results saved to: {save_dir}")



def denormalize(tensor, device):
    """Convert normalized image to pixel space [0,1]"""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    return tensor * std + mean


def tensor_to_pil(tensor, device):
    """Convert tensor to PIL Image"""
    img = denormalize(tensor, device).clamp(0, 1)
    img = img.permute(1, 2, 0).cpu().numpy()
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img)

def display_banner():
    print("███████╗ ██████╗ ███╗   ██╗███████╗")
    print("██╔════╝██╔═══██╗████╗  ██║██╔════╝")
    print("█████╗  ██║   ██║██╔██╗ ██║███████╗")
    print("██╔══╝  ██║   ██║██║╚██╗██║╚════██║")
    print("██║     ╚██████╔╝██║ ╚████║███████║")
    print("╚═╝      ╚═════╝ ╚═╝  ╚═══╝╚══════╝")
    print("                                   ")


