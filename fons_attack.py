import math
import random
import torch
import numpy as np
from scipy.fftpack import dct, idct
class ModelPredictor:
    """Unified model prediction API interface"""

    def __init__(self, model):
        self.model = model
        self.query_count = 0

    def predict(self, image):
        """
        Black-box prediction API
        Input: Single image tensor [C, H, W]
        Output: Predicted class label
        """
        with torch.no_grad():
            outputs = self.model(image.unsqueeze(0))
            _, predicted = torch.max(outputs, 1)
            self.query_count += 1
        return predicted.item()

    def reset_counter(self):
        """Reset query counter"""
        self.query_count = 0


class FONSAttack:
    """
    Frequency-Optimized Noise Sparsification (FONS)

    Args:
        predictor: ModelPredictor instance
        epsilon: Perturbation magnitude limit
        max_queries: Maximum query limit
        adaptive_scaling: Enable adaptive scaling
    """

    def __init__(self, predictor, epsilon=0.03, max_queries=500, adaptive_scaling=True, compress_factor=0.5, rmse_limit=0.1):
        self.predictor = predictor
        self.epsilon = epsilon
        self.max_queries = max_queries
        self.adaptive_scaling = adaptive_scaling
        self.device = next(predictor.model.parameters()).device
        self.compress_factor = compress_factor
        self.rmse_limit = rmse_limit
        # Normalization parameters
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(self.device)

    def attack(self, x_orig, true_label, band_strategies_name, T_scale, T_attempt, k_down, k_up):
        """Execute the three-stage attack pipeline"""
        start_queries = self.predictor.query_count

        # Convert to pixel space [0,1]
        x_orig_pixel = self.denormalize(x_orig)

        # Stage 1: Frequency-optimized initialization
        x_adv_init, success_init = self._stage1_initial_attack(x_orig_pixel, true_label, band_strategies_name, T_scale, T_attempt, k_down, k_up)
        if not success_init:
            return x_orig, False, self.predictor.query_count - start_queries
        # Stage 2: Noise Sparsification

        # Global noise compression
        x_adv_linf, success_compress = self._stage2_compress_linf(
            x_orig_pixel, x_adv_init, true_label
        )

        # Localized geometric compression
        x_adv_l2, success_l2 = self._stage3_compress_l2(
            x_orig_pixel, x_adv_linf, true_label
        )

        # RMSE check against limit
        if self.rmse_limit is not None:
            # Calculate RMSE
            diff = x_adv_l2 - x_orig_pixel

            if hasattr(diff, 'cpu'):
                diff_np = diff.cpu().detach().numpy()
                x_orig_pixel_np = x_orig_pixel.cpu().detach().numpy()
            else:
                diff_np = diff
                x_orig_pixel_np = x_orig_pixel

            if len(x_orig_pixel_np.shape) == 4:  # If batch dimension exists (batch, w, h, c)
                batch_size, w, h, c = x_orig_pixel_np.shape
                rmse = np.sqrt(np.mean(diff_np ** 2, axis=(1, 2, 3)))
            else:
                w, h, c = x_orig_pixel_np.shape
                sum_squared_diff = np.sum(diff_np ** 2)
                rmse = np.sqrt(sum_squared_diff / (w * h * c))
            print(f"Calculated RMSE: {rmse:.6f}, RMSE limit: {self.rmse_limit}")

            # If RMSE exceeds the limit, mark as failure
            if rmse > self.rmse_limit:
                total_queries = self.predictor.query_count - start_queries
                return x_orig, False, total_queries

        # Convert back to normalized space
        x_adv_final_normalized = self.normalize(x_adv_l2)

        total_queries = self.predictor.query_count - start_queries
        return x_adv_final_normalized, success_compress, total_queries

    def denormalize(self, tensor):
        """Convert normalized image to pixel space [0,1]"""
        return tensor * self.std + self.mean

    def normalize(self, tensor):
        """Convert pixel space [0,1] image to normalized space"""
        return (tensor - self.mean) / self.std

    def _stage1_initial_attack(self, x_orig_pixel, true_label, band_strategies_name, T_scale, T_attempt, k_down, k_up):
        """Stage 1: Generate initial adversarial sample with frequency-optimized noise"""
        # Define frequency band strategies with different spectral distributions
        if band_strategies_name == 'low':
            band_strategies = [
                {'low': 1.00, 'mid': 0.00, 'high': 0.00, 'name': "low-Freq Dominant"},
            ]
        elif band_strategies_name == 'mid':
            band_strategies = [
                {'low': 0.00, 'mid': 1.00, 'high': 0.00, 'name': "Mid-Freq Dominant"},
            ]

        # Store best candidate from each strategy
        strategy_results = []

        # Iterate through all frequency band strategies
        for strategy in band_strategies:
            print(f"\n=== Trying strategy: {strategy['name']} ===")
            # Track found samples for current strategy
            current_samples = []
            best_candidate = None
            best_l2_dist = float('inf')

            # Initialize perturbation scale
            current_scale = self.epsilon * 0.3

            # Scale adjustment loop
            for step in range(T_scale):
                # Exit early if we've found enough samples
                if len(current_samples) >= 2:
                    print(f"Found 2 samples for {strategy['name']}, advancing to next strategy")
                    break

                print(f"Scale step {step + 1}/10, Current scale: {current_scale:.5f}")

                # Attempt to find adversarial sample at current scale
                for attempt in range(T_attempt):
                    # Generate adaptive mixed noise for current band strategy
                    mixed_noise = self._generate_adaptive_mixed_noise(
                        x_orig_pixel,
                        strategy['low'],
                        strategy['mid'],
                        strategy['high']
                    )

                    # Create candidate and clamp to valid pixel range
                    x_candidate = x_orig_pixel + mixed_noise * current_scale
                    x_candidate = torch.clamp(x_candidate, 0, 1)

                    # Query black-box model
                    x_candidate_norm = self.normalize(x_candidate)
                    pred = self.predictor.predict(x_candidate_norm)

                    # Verify adversarial success
                    if pred != true_label:
                        # Calculate distance metrics
                        l2_dist = torch.norm(x_candidate - x_orig_pixel, p=2).item()
                        linf_dist = torch.max(torch.abs(x_candidate - x_orig_pixel)).item()


                        print(f"Success! Scale: {current_scale:.5f}, "
                              f"L2: {l2_dist:.5f}, L∞: {linf_dist:.5f}")

                        # Store successful candidate
                        current_samples.append({
                            'x': x_candidate,
                            'l2': l2_dist,
                            'linf': linf_dist
                        })

                        # Update best candidate for current strategy
                        if l2_dist < best_l2_dist:
                            best_candidate = x_candidate
                            best_l2_dist = l2_dist

                        # Reduce scale for next attempt
                        current_scale *= k_down
                        break
                else:
                    # All attempts failed
                    current_scale *= k_up

            # Store best candidate from this strategy
            if best_candidate is not None:
                best_sample = min(current_samples, key=lambda x: x['l2'])
                strategy_results.append({
                    'candidate': best_sample['x'],
                    'l2': best_sample['l2'],
                    'linf': best_sample['linf'],
                    'strategy': strategy['name']
                })
                print(f"Strategy {strategy['name']} best l2: {best_sample['l2']:.5f}")
            else:
                print(f"Strategy {strategy['name']} failed to find valid samples")

        # Select global best candidate across all strategies
        if strategy_results:
            best_result = min(strategy_results, key=lambda x: x['l2'])
            print(f"Stage 1 completed! Optimal strategy: {best_result['strategy']}, "
                  f" L2: {best_result['l2']:.5f}, L∞: {best_result['linf']:.5f}")
            return best_result['candidate'], True


        return x_orig_pixel, False
    # === Global Noise Compression ===
    def _stage2_compress_linf(self, x_orig_pixel, x_adv_init_pixel, true_label):
        """Stage 2: Compress noise in pixel space using binary search"""
        print("Entering Stage 2: Global Noise Compression")

        current_pert = x_adv_init_pixel - x_orig_pixel
        current_linf = current_pert.abs().max().item()
        initial_linf = current_linf
        print(f"Initial L∞ perturbation: {current_linf:.5f}")

        # Binary search parameters
        binary_search_depth = 8  # Binary search depth
        best_compress_factor = 1.0  # Initial no compression

        # Perform binary search to find optimal compression factor
        low, high = 0.0, 1.0

        for step in range(binary_search_depth):
            if self.predictor.query_count >= self.max_queries:
                print("Reached maximum query limit, ending Stage 2 early")
                break

            # Calculate intermediate compression factor
            mid = (low + high) / 2.0

            # Apply compression
            candidate_pert = current_pert * mid
            candidate_adv = x_orig_pixel + candidate_pert
            candidate_adv = candidate_adv.clamp(0, 1)

            # Normalize and query model
            candidate_adv_normalized = self.normalize(candidate_adv)
            pred = self.predictor.predict(candidate_adv_normalized)

            if pred != true_label:
                # Compression successful, try more aggressive compression
                high = mid
                best_compress_factor = mid
                new_linf = candidate_pert.abs().max().item()
                print(f"Binary search step {step + 1}: L∞={new_linf:.5f} (compression factor={mid:.3f})")
            else:
                # Compression failed, reduce compression strength
                low = mid

        # Apply optimal compression factor
        if best_compress_factor < 1.0:
            current_pert = current_pert * best_compress_factor
            x_adv_init_pixel = x_orig_pixel + current_pert
            x_adv_init_pixel = x_adv_init_pixel.clamp(0, 1)

            final_linf = current_pert.abs().max().item()
            improvement = initial_linf - final_linf
            print(f"Stage 2 completed: L∞ reduced from {initial_linf:.5f} to {final_linf:.5f} (improvement: {improvement:.5f})")
        else:
            print("Stage 2: No effective compression factor found")

        return x_adv_init_pixel, True

    # === Stage 3: Localized Geometric Compression ===
    def _stage3_compress_l2(self, x_orig_pixel, x_adv_pixel, true_label):
        """Stage 3: Random shape region L2 noise compression"""
        print("Entering Stage 3: Localized Geometric Compression")

        # Get current device
        device = x_orig_pixel.device

        # Get image dimensions
        _, H, W = x_orig_pixel.shape

        # 1. Calculate region radius based on image dimensions
        min_dim = min(H, W)

        # Minimum region radius
        min_radius = max(4, int(min_dim * 0.015))  # Ensure minimum radius of 4 pixels

        # Maximum region radius
        max_radius = min(48, int(min_dim * 0.10))  # Limit maximum radius to 48 pixels

        # Ensure maximum radius is at least twice the minimum radius
        max_radius = max(max_radius, min_radius * 2)

        # 2. Calculate number of regions based on remaining queries
        remaining_queries = self.max_queries - self.predictor.query_count

        # Estimate queries needed per region
        queries_per_region = 1
        # Calculate number of processable regions
        num_regions = int(remaining_queries / queries_per_region)

        # Set reasonable upper and lower limits
        min_regions = 30  # Process at least 30 regions
        max_regions = 5000  # Process at most 300 regions

        # Apply constraints
        num_regions = max(min_regions, min(max_regions, num_regions))

        print(f"Dynamic parameters: Image size={H}x{W}, Remaining queries={remaining_queries}")
        print(f"Region radius: {min_radius}-{max_radius} (based on image size)")
        print(f"Number of regions: {num_regions} (based on remaining queries)")

        # Current best adversarial example
        best_adv = x_adv_pixel.clone()
        best_l2 = torch.norm(best_adv - x_orig_pixel, p=2).item()

        # Random shape generator
        shape_generator = self.RandomShapeGenerator(
            image_size=x_orig_pixel.shape[1:],
            min_radius=min_radius,
            max_radius=max_radius,
            device=device
        )

        # Process random regions
        for region_idx in range(num_regions):
            if self.predictor.query_count >= self.max_queries:
                return best_adv, True

            # 1. Generate random shape region
            mask, center = shape_generator.generate()

            # 2. Region compression
            compress_factor = self.compress_factor

            if self.predictor.query_count >= self.max_queries:
                break

            # Compress noise within the region
            noise = best_adv - x_orig_pixel
            compressed_noise = noise * compress_factor

            # Create candidate image
            candidate = best_adv.clone()
            candidate = torch.where(mask, x_orig_pixel + compressed_noise, candidate)
            candidate = torch.clamp(candidate, 0, 1)

            # Query model
            candidate_norm = self.normalize(candidate)
            pred = self.predictor.predict(candidate_norm)

            # Check if adversarial property is maintained
            if pred != true_label:
                best_adv = candidate
                new_l2 = torch.norm(candidate - x_orig_pixel, p=2).item()
                if new_l2 < best_l2:
                    # print(f"{compress_step}")
                    best_l2 = new_l2
                    print(f"Region {region_idx} compressed successfully: L2={best_l2:.5f}")

        return best_adv, True

    # === Helper Classes and Methods ===
    class RandomShapeGenerator:
        """Random geometric shape generator"""

        def __init__(self, image_size, min_radius=4, max_radius=32, device='cuda'):
            self.H, self.W = image_size
            self.min_radius = min_radius
            self.max_radius = max_radius
            self.device = device
            self.last_shape = ""

        def generate(self):
            """Generate random geometric mask"""
            shape_type = random.choice(["circle", "ellipse", "blob"])
            self.last_shape = shape_type

            cx = random.randint(0, self.W - 1)
            cy = random.randint(0, self.H - 1)
            r = random.randint(self.min_radius, self.max_radius)
            r2 = random.randint(self.min_radius, self.max_radius) if shape_type == "ellipse" else r

            y, x = torch.meshgrid(
                torch.arange(self.H, device=self.device),
                torch.arange(self.W, device=self.device),
                indexing='ij'
            )
            mask = torch.zeros((self.H, self.W), dtype=torch.bool, device=self.device)

            if shape_type == "circle":
                dist = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                mask = dist <= r

            elif shape_type == "ellipse":
                angle = random.uniform(0, math.pi)
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                dx, dy = x - cx, y - cy
                rotated_x = dx * cos_a - dy * sin_a
                rotated_y = dx * sin_a + dy * cos_a
                mask = (rotated_x ** 2 / r ** 2 + rotated_y ** 2 / r2 ** 2) <= 1

            elif shape_type == "blob":
                dist = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                noise = torch.randn((self.H, self.W), device=self.device) * 0.3
                dist += noise
                mask = dist <= r * 0.9

            return mask, (cx, cy)


    def _generate_adaptive_mixed_noise(self, x_orig, low_ratio, mid_ratio, high_ratio):
        """Generate adaptive mixed-frequency noise"""
        low_noise = self._generate_band_noise(x_orig.shape, x_orig.device, 'low', 0.3)

        mid_noise = self._generate_band_noise(x_orig.shape, x_orig.device, 'mid', 0.6)

        high_noise = self._generate_band_noise(x_orig.shape, x_orig.device, 'high', 0.9)

        total_weight = low_ratio + mid_ratio + high_ratio


        weighted_noise = ( low_noise * low_ratio  +  mid_noise * mid_ratio +   high_noise * high_ratio ) / total_weight  # 归一化保持总体能量稳定

        return weighted_noise

    @staticmethod
    def _generate_band_noise(image_shape, device, band_type, ratio):
        """Generate band-specific noise using DCT"""
        c, h, w = image_shape
        noise = torch.randn(c, h, w, device=device)

        noise_np = noise.cpu().numpy()
        dct_noise = np.zeros_like(noise_np)
        for ch in range(c):
            dct_noise[ch] = dct(dct(noise_np[ch], axis=0, norm='ortho'), axis=1, norm='ortho')

        mask = np.zeros((h, w), dtype=bool)

        if band_type == 'low':
            cutoff = int(h * ratio)
            mask[:cutoff, :cutoff] = True
        elif band_type == 'mid':
            low_cut = int(h * 0.3)
            high_cut = int(h * ratio)
            mask[low_cut:high_cut, low_cut:high_cut] = True
        elif band_type == 'high':
            cutoff = int(h * (1 - ratio))
            mask[cutoff:, cutoff:] = True

        for ch in range(c):
            dct_noise[ch][~mask] = 0

        idct_noise = np.zeros_like(dct_noise)
        for ch in range(c):
            idct_noise[ch] = idct(idct(dct_noise[ch], axis=0, norm='ortho'), axis=1, norm='ortho')

        return torch.tensor(idct_noise, device=device).float()