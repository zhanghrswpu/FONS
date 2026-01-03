import argparse
import os
import time
import torch
from PIL import Image

from fons_attack import FONSAttack, ModelPredictor
from model_utils import create_model, load_labels, get_transform, display_banner
from model_utils import load_dataset, save_attack_results, DATASET_CONFIG


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='FONS: Frequency-Optimized Noise Sparsification')

    # Attack configuration
    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'batch'],
                        help='Attack mode: single image or batch evaluation')
    parser.add_argument('--image_path', type=str, default=None,
                        help='Path to input image (for single mode)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--dataset', type=str, default='imagenet',
                        choices=['imagenet', 'cifar10'],
                        help='Dataset to use for attack')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Root directory for dataset')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples for batch evaluation')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for evaluation')
    parser.add_argument('--model_type', type=str, default='resnet50',
                        choices=['resnet50', 'resnet101', 'densenet121', 'vgg16', 'cifar10_custom'],
                        help='Model architecture to attack')
    parser.add_argument('--weights_path', type=str, default=None,
                        help='Path to custom model weights')
    parser.add_argument('--max_queries', type=int, default=1000,
                        help='Maximum number of queries')
    parser.add_argument('--epsilon', type=float, default=0.06,
                        help='Perturbation magnitude limit')
    parser.add_argument('--label_path', type=str, default='imagenet_labels.txt',
                        help='Path to ImageNet class labels')
    parser.add_argument('--rmse_limit', type=float, default=0.1,
                        help='RMSE (Root Mean Square Error) limit for perturbation quality. If set, ensures RMSE between original and adversarial image does not exceed this value.')

    # ImageNet raw data options
    parser.add_argument('--val_path', type=str, default=None,
                        help='Path to ImageNet validation data (tar or directory)')
    parser.add_argument('--devkit_path', type=str, default=None,
                        help='Path to ImageNet devkit (tar or directory)')
    parser.add_argument('--band_strategies', type=str, default='low',
                        help='stage1 strategies ')
    parser.add_argument('--compress_factor', type=float, default='0.2',
                        help='compress factor')

    parser.add_argument('--T_scale', type=int, default=25,
                        help='Maximum outer iterations in frequency-optimized initialization')
    parser.add_argument('--T_attempt', type=int, default=5,
                        help='Maximum attempts per iteration in frequency-optimized initialization')
    parser.add_argument('--k_down', type=float, default=0.8,
                        help='Scaling factor down coefficient')
    parser.add_argument('--k_up', type=float, default=1.2,
                        help='Scaling factor up coefficient')

    args = parser.parse_args()

    display_banner()
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = create_model(
        model_type=args.model_type,
        dataset=args.dataset,
        weights_path=args.weights_path
    ).to(device)
    predictor = ModelPredictor(model)

    # Load class labels
    classes = load_labels(args.dataset, args.label_path)


    # Prepare dataset loader arguments
    dataset_kwargs = {
        'dataset_name': args.dataset,
        'data_root': args.data_root,
        'is_val': True,
        'num_samples': args.num_samples if args.mode == 'batch' else None
    }

    # Add ImageNet raw data options if provided
    if args.dataset == 'imagenet' and args.val_path and args.devkit_path:
        dataset_kwargs['val_path'] = args.val_path
        dataset_kwargs['devkit_path'] = args.devkit_path

    # Execute selected mode
    if args.mode == 'single':
        if not args.image_path:
            raise ValueError("Image path required for single mode")
        attack_single_image(
            args.image_path,
            args.output_dir,
            predictor,
            classes,
            device,
            args.dataset,
            epsilon=args.epsilon,
            max_queries=args.max_queries,
            band_strategies=args.band_strategies,
            compress_factor=args.compress_factor,
            rmse_limit=args.rmse_limit,
            t_scale=args.T_scale,
            t_attempt=args.T_attempt,
            k_down=args.k_down,
            k_up=args.k_up
        )
    elif args.mode == 'batch':
        evaluate_attack_performance(
            predictor,
            classes,
            device,
            dataset_kwargs,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            epsilon=args.epsilon,
            max_queries=args.max_queries,
            band_strategies=args.band_strategies,
            compress_factor=args.compress_factor,
            rmse_limit=args.rmse_limit,
            t_scale=args.T_scale,
            t_attempt=args.T_attempt,
            k_down=args.k_down,
            k_up=args.k_up
        )


def attack_single_image(image_path, output_dir, predictor, classes, device,
                        dataset_name, epsilon=0.06, max_queries=1000, band_strategies='mid', compress_factor=0.2, rmse_limit=0.1, t_scale=25, t_attempt=5, k_down=0.8, k_up=0.6):
    """Generate adversarial example for a single image"""
    # Get dataset config
    config = DATASET_CONFIG[dataset_name]

    # Load and preprocess image
    transform = get_transform(dataset_name)
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).to(device)

    # Get original prediction
    orig_pred = predictor.predict(image_tensor)
    print(f"Original prediction: {classes[orig_pred]}")

    # Create attacker
    attacker = FONSAttack(
        predictor,
        epsilon=epsilon,
        max_queries=max_queries,
        compress_factor=compress_factor,
        rmse_limit=rmse_limit
    )

    # Execute attack
    print(f"Starting attack... (epsilon={epsilon}, max_queries={max_queries})")
    start_time = time.time()
    adv_image, success, queries = attacker.attack(image_tensor, orig_pred, band_strategies, t_scale, t_attempt, k_down, k_up)
    elapsed = time.time() - start_time

    # Get adversarial prediction
    adv_pred = predictor.predict(adv_image)

    # Calculate L2 distance
    mean = torch.tensor(config['mean']).view(3, 1, 1).to(device)
    std = torch.tensor(config['std']).view(3, 1, 1).to(device)
    x_orig_pixel = image_tensor * std + mean
    x_adv_pixel = adv_image * std + mean
    l2_dist = torch.norm(x_adv_pixel - x_orig_pixel, p=2).item()

    # Print results
    print(f"\nAttack result: {'Success' if success else 'Failure'}")
    print(f"Original label: {classes[orig_pred]} -> Adversarial label: {classes[adv_pred]}")
    print(f"Queries used: {queries}")
    print(f"L2 distance: {l2_dist:.5f}")
    print(f"Time elapsed: {elapsed:.2f} seconds")

    # Save results
    filename_prefix = os.path.splitext(os.path.basename(image_path))[0]
    save_attack_results(
        image_tensor, adv_image,
        orig_pred, adv_pred,
        classes, output_dir,
        filename_prefix=filename_prefix
    )


def evaluate_attack_performance(predictor, classes, device, dataset_kwargs,
                                output_dir='results', batch_size=1,
                                epsilon=0.06, max_queries=1000, band_strategies='mid', compress_factor=0.2, rmse_limit=0.1, t_scale=25, t_attempt=5, k_down=0.8, k_up=0.6):
    """Evaluate attack performance on a dataset"""
    # Load dataset
    dataset = load_dataset(**dataset_kwargs)
    testloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )

    # Create attacker
    attacker = FONSAttack(
        predictor,
        epsilon=epsilon,
        max_queries=max_queries,
        compress_factor=compress_factor,
        rmse_limit=rmse_limit
    )

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    print(f"All results will be saved to: {output_dir}")

    # Initialize metrics
    total_samples = 0
    successful_attacks = 0
    total_queries = 0
    total_l2 = 0.0
    results = []

    print(f"Starting batch evaluation with {dataset_kwargs.get('num_samples', 'all')} samples...")

    for i, (images, labels) in enumerate(testloader):
        if total_samples >= dataset_kwargs.get('num_samples', float('inf')):
            break

        for j in range(images.size(0)):
            if total_samples >= dataset_kwargs.get('num_samples', float('inf')):
                break

            total_samples += 1
            image = images[j].to(device)
            label = labels[j].item()

            predictor.reset_counter()
            orig_pred = predictor.predict(image)

            # Only attack correctly classified samples
            if orig_pred != label:
                print(f"Sample {total_samples}: Model misclassified ({classes[label]}->{classes[orig_pred]}), skipping")
                total_samples -= 1
                continue

            print(f"\nAttacking sample {total_samples}: {classes[label]}")

            # Execute attack
            adv_image, success, queries = attacker.attack(image, label, band_strategies, t_scale, t_attempt, k_down, k_up)
            adv_pred = predictor.predict(adv_image)

            # Calculate L2 distance
            config = DATASET_CONFIG[dataset_kwargs['dataset_name']]
            mean = torch.tensor(config['mean']).view(3, 1, 1).to(device)
            std = torch.tensor(config['std']).view(3, 1, 1).to(device)
            x_orig_pixel = image * std + mean
            x_adv_pixel = adv_image * std + mean
            l2_dist = torch.norm(x_adv_pixel - x_orig_pixel, p=2).item()

            # Update metrics
            if success:
                successful_attacks += 1
                total_queries += queries
                total_l2 += l2_dist

                # Save results
                sample_dir = os.path.join(output_dir, f"sample_{total_samples}")
                save_attack_results(
                    image, adv_image,
                    label, adv_pred,
                    classes, sample_dir,
                    filename_prefix=f"attack_{total_samples}"
                )

            # Store result
            results.append({
                "original_label": label,
                "adversarial_label": adv_pred,
                "success": success,
                "queries": queries,
                "l2_distance": l2_dist,
                "save_path": sample_dir if success else None
            })

            print(f"Result: {'Success' if success else 'Failure'}")
            print(f"Queries: {queries}, L2 distance: {l2_dist:.5f}")

    # Calculate final metrics
    success_rate = (successful_attacks / total_samples) * 100 if total_samples > 0 else 0
    avg_queries = total_queries / successful_attacks if successful_attacks > 0 else 0
    avg_l2 = total_l2 / successful_attacks if successful_attacks > 0 else 0

    # Print summary
    print("\n" + "=" * 50)
    print("Attack Performance Summary")
    print("=" * 50)
    print(f"Total samples: {total_samples}")
    print(f"Successful attacks: {successful_attacks}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average queries (successful): {avg_queries:.2f}")
    print(f"Average L2 distance (successful): {avg_l2:.5f}")
    print("=" * 50)

    # Save performance summary
    with open(os.path.join(output_dir, "performance_summary.txt"), "w") as f:
        f.write("FOGCA Attack Performance Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"Dataset: {dataset_kwargs['dataset_name']}\n")
        f.write(f"Samples: {total_samples}\n")
        f.write(f"Successful attacks: {successful_attacks}\n")
        f.write(f"Success rate: {success_rate:.2f}%\n")
        f.write(f"Avg queries: {avg_queries:.2f}\n")
        f.write(f"Avg L2 distance: {avg_l2:.5f}\n")

    return {
        "success_rate": success_rate,
        "avg_queries": avg_queries,
        "avg_l2": avg_l2,
        "results": results
    }


if __name__ == "__main__":
    main()