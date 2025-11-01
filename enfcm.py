# enhanced_fcm_steps_final.py
import argparse
import glob
import os

import cv2
import mahotas
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from scipy.ndimage import gaussian_filter, uniform_filter, binary_fill_holes
from skimage.color import label2rgb
from skimage.io import imread
from skimage.measure import label
from skimage.morphology import remove_small_objects, closing, square


# ================== Utilities ==================
def clean_mask(raw_mask, min_size=1000):
    mask = binary_fill_holes(raw_mask.astype(bool))
    mask = remove_small_objects(mask, min_size=min_size)
    mask = closing(mask, square(3))
    labels = label(mask, connectivity=1)
    if labels.max() > 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        largest = counts.argmax()
        mask = (labels == largest)
    return mask.astype(np.uint8)


def overlay_on_image(base_img, label_img, alpha=0.4):
    rgb = label2rgb(label_img, base_img, alpha=alpha, bg_label=0)
    return np.asarray(rgb, dtype=np.float32)


def save_gray_image(path, img):
    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img_u8)


def save_rgb_image(path, rgb_img):
    if rgb_img.dtype != np.uint8:
        rgb_img = np.clip(rgb_img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def compute_metrics(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    dice = 2 * intersection / (pred_mask.sum() + gt_mask.sum() + 1e-8)
    iou = intersection / (union + 1e-8)
    return dice, iou


# ================== Base Enhanced FCM ==================
class EEFCM_Base:
    def __init__(self, image, num_clusters=3, m=2.0, max_iter=150, error=1e-5,
                 alpha=0.8, beta=0.2, gamma=0.2, denoise_sigma=1.0):
        if image is None:
            raise ValueError("image is None")
        self.image = image.astype(np.float32)
        self.num_clusters = int(num_clusters)
        self.m = float(m)
        self.max_iter = int(max_iter)
        self.error = float(error)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.denoise_sigma = float(denoise_sigma)

    @staticmethod
    def _normalize(img):
        mn, mx = np.min(img), np.max(img)
        if mx > mn:
            return (img - mn) / (mx - mn)
        return img * 0.0

    def preprocess(self):
        img = self._normalize(self.image)
        smooth = gaussian_filter(img, sigma=self.denoise_sigma)
        return smooth

    def _run_fcm_on_features(self, features):
        features = np.asarray(features, dtype=np.float64)
        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            features,
            c=self.num_clusters,
            m=self.m,
            error=self.error,
            maxiter=self.max_iter,
            init=None
        )
        return cntr, u


# ================== Step Classes ==================
class EEFCM_Step1_Edge(EEFCM_Base):
    def compute_edge_map(self, smooth_img):
        gx = cv2.Sobel(smooth_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth_img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return self._normalize(grad)

    def segment(self, use_edge=True, tumor_cluster=None, hard_threshold=None):
        smooth = self.preprocess()
        H, W = smooth.shape
        flat_intensity = smooth.flatten()
        edge_map = self.compute_edge_map(smooth)

        if use_edge:
            flat_edge = edge_map.flatten()
            features = np.vstack([self.alpha * flat_intensity, self.beta * flat_edge])
        else:
            features = np.vstack([self.alpha * flat_intensity])

        cntr, u = self._run_fcm_on_features(features)
        hard_labels = np.argmax(u, axis=0).reshape((H, W))

        if tumor_cluster is None:
            centers = np.asarray(cntr)
            tumor_cluster = int(np.argmax(centers[:, 0]))
        if hard_threshold is None:
            tumor_mask = (hard_labels == tumor_cluster).astype(np.uint8)
        else:
            tumor_mask = (u[tumor_cluster, :].reshape(H, W) >= float(hard_threshold)).astype(np.uint8)
        return smooth, edge_map, None, hard_labels, tumor_mask, u


class EEFCM_Step2_EdgeTexture(EEFCM_Base):
    def compute_edge_map(self, smooth_img):
        gx = cv2.Sobel(smooth_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth_img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return self._normalize(grad)

    def compute_texture_map(self, smooth_img):
        return mahotas.features.haralick(smooth_img.astype(np.uint8), compute_14th_feature=True)

    def segment(self, tumor_cluster=None, hard_threshold=None):
        smooth = self.preprocess()
        H, W = smooth.shape
        edge_map = self.compute_edge_map(smooth)
        tex_map = self.compute_texture_map(smooth)
        tex_map = self._normalize(tex_map.mean(axis=0))
        tex_map = np.tile(tex_map, (H * W, 1)).T

        features = np.vstack([self.alpha * smooth.flatten(),
                              self.beta * edge_map.flatten(),
                              self.gamma * tex_map])
        cntr, u = self._run_fcm_on_features(features)
        hard_labels = np.argmax(u, axis=0).reshape((H, W))

        if tumor_cluster is None:
            centers = np.asarray(cntr)
            tumor_cluster = int(np.argmax(centers[:, 0]))
        if hard_threshold is None:
            tumor_mask = (hard_labels == tumor_cluster).astype(np.uint8)
        else:
            tumor_mask = (u[tumor_cluster, :].reshape(H, W) >= float(hard_threshold)).astype(np.uint8)
        return smooth, edge_map, tex_map, hard_labels, tumor_mask, u


class EEFCM_Step3_Fusion(EEFCM_Base):
    def compute_edge_map(self, smooth_img):
        gx = cv2.Sobel(smooth_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth_img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return self._normalize(grad)

    def compute_texture_map(self, smooth_img):
        return mahotas.features.haralick(smooth_img.astype(np.uint8), compute_14th_feature=True)

    def segment(self, tumor_cluster=None, hard_threshold=None):
        smooth = self.preprocess()
        H, W = smooth.shape
        edge_map = self.compute_edge_map(smooth)
        tex_map = self.compute_texture_map(smooth)
        tex_map = self._normalize(tex_map.mean(axis=0))
        tex_map = np.tile(tex_map, (H * W, 1)).T
        features = np.vstack([self.alpha * smooth.flatten(),
                              self.beta * edge_map.flatten(),
                              self.gamma * tex_map])
        cntr, u = self._run_fcm_on_features(features)
        hard_labels = np.argmax(u, axis=0).reshape((H, W))
        if tumor_cluster is None:
            centers = np.asarray(cntr)
            tumor_cluster = int(np.argmax(centers[:, 0]))
        if hard_threshold is None:
            tumor_mask = (hard_labels == tumor_cluster).astype(np.uint8)
        else:
            tumor_mask = (u[tumor_cluster, :].reshape(H, W) >= float(hard_threshold)).astype(np.uint8)
        return smooth, edge_map, tex_map, hard_labels, tumor_mask, u


class EEFCM_Step4_Spatial(EEFCM_Base):
    def compute_edge_map(self, smooth_img):
        gx = cv2.Sobel(smooth_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth_img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return self._normalize(grad)

    def compute_texture_map(self, smooth_img):
        return mahotas.features.haralick(smooth_img.astype(np.uint8), compute_14th_feature=True)

    def spatial_fcm_update(self, soft_u, lambda_=0.5, iterations=2):
        u_new = soft_u.copy()
        for _ in range(iterations):
            u_avg = np.empty_like(u_new)
            for i in range(u_new.shape[0]):
                u_avg[i] = uniform_filter(u_new[i], size=3)
            u_new = (u_new + lambda_ * u_avg) / (1 + lambda_)
        u_new /= u_new.sum(axis=0, keepdims=True)
        return u_new

    def segment(self, tumor_cluster, hard_threshold=None, lambda_=0.6, iterations=3):
        smooth = self.preprocess()
        H, W = smooth.shape
        edge_map = self.compute_edge_map(smooth)
        tex_map = self.compute_texture_map(smooth)
        tex_map = self._normalize(tex_map.mean(axis=0))
        tex_map = np.tile(tex_map, (H * W, 1)).T

        features = np.vstack([self.alpha * smooth.flatten(),
                              self.beta * edge_map.flatten(),
                              self.gamma * tex_map])
        cntr, u = self._run_fcm_on_features(features)
        soft_u = u.reshape((self.num_clusters, H, W))
        soft_u_spatial = self.spatial_fcm_update(soft_u, lambda_=lambda_, iterations=iterations)
        hard_labels = np.argmax(soft_u_spatial, axis=0)
        if hard_threshold is None:
            tumor_mask = (hard_labels == tumor_cluster).astype(np.uint8)
        else:
            tumor_mask = (soft_u_spatial[tumor_cluster] >= float(hard_threshold)).astype(np.uint8)
        return smooth, edge_map, tex_map, hard_labels, tumor_mask, soft_u_spatial


# ================== Runner ==================
def find_image_path_by_name(image_name, base_data_dir="./data/brain_tumor_dataset"):
    for label_dir in ["yes", "no"]:
        for ext in ["jpg", "jpeg", "png", "JPG", "PNG", "JPEG"]:
            search_pattern = os.path.join(base_data_dir, label_dir, f"{image_name}.{ext}")
            if os.path.exists(search_pattern):
                return search_pattern
    for label_dir in ["yes", "no"]:
        search_pattern = os.path.join(base_data_dir, label_dir, f"{image_name}.*")
        found_files = glob.glob(search_pattern)
        if found_files:
            return found_files[0]
    return None


def process_image(image_path, output_base_dir="outputs"):
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    output_dir = os.path.join(output_base_dir, image_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Processing {image_path}...")
    img = imread(image_path, as_gray=True).astype(np.float32)
    gt_path = None
    for ext in ["_mask.png", "_mask.jpg", "_mask.jpeg"]:
        potential_gt_path = os.path.splitext(image_path)[0] + ext
        if os.path.exists(potential_gt_path):
            gt_path = potential_gt_path
            break
    steps = []

    base_fcm_cntr, _ = EEFCM_Base(img)._run_fcm_on_features(np.vstack([img.flatten()]))
    tumor_cluster_to_use = int(np.argmax(base_fcm_cntr[:, 0]))
    print(f"Dynamically determined tumor cluster: {tumor_cluster_to_use}")
    # Step 0: Baseline Intensity Only
    seg0 = EEFCM_Step1_Edge(img, num_clusters=3, alpha=0.8, beta=0.0)
    smooth0, _, _, labels0, mask0, u0 = seg0.segment(use_edge=False, tumor_cluster=tumor_cluster_to_use)
    mask0 = clean_mask(mask0)
    save_gray_image(os.path.join(output_dir, "mask_baseline.png"), mask0)
    save_rgb_image(os.path.join(output_dir, "overlay_baseline.png"), overlay_on_image(smooth0, labels0))
    steps.append(("Baseline", smooth0, None, None, labels0, mask0, u0))
    # Step 1: Edge
    seg1 = EEFCM_Step1_Edge(img, num_clusters=3, alpha=0.8, beta=0.2)
    smooth1, edge1, _, labels1, mask1, u1 = seg1.segment(tumor_cluster=tumor_cluster_to_use)
    mask1 = clean_mask(mask1)
    save_gray_image(os.path.join(output_dir, "mask_step1.png"), mask1)
    save_rgb_image(os.path.join(output_dir, "overlay_step1.png"), overlay_on_image(smooth1, labels1))
    steps.append(("Step1_Edge", smooth1, edge1, None, labels1, mask1, u1))
    # Step 2: Edge + Texture
    seg2 = EEFCM_Step2_EdgeTexture(img, num_clusters=3, alpha=0.7, beta=0.2, gamma=0.2)
    smooth2, edge2, tex2, labels2, mask2, u2 = seg2.segment(tumor_cluster=tumor_cluster_to_use)
    mask2 = clean_mask(mask2)
    save_gray_image(os.path.join(output_dir, "mask_step2.png"), mask2)
    save_rgb_image(os.path.join(output_dir, "overlay_step2.png"), overlay_on_image(smooth2, labels2))
    steps.append(("Step2_EdgeTexture", smooth2, edge2, tex2, labels2, mask2, u2))
    # Step 3: Fusion
    seg3 = EEFCM_Step3_Fusion(img, num_clusters=3, alpha=0.6, beta=0.2, gamma=0.2)
    smooth3, edge3, tex3, labels3, mask3, u3 = seg3.segment(tumor_cluster=tumor_cluster_to_use)
    mask3 = clean_mask(mask3)
    save_gray_image(os.path.join(output_dir, "mask_step3.png"), mask3)
    save_rgb_image(os.path.join(output_dir, "overlay_step3.png"), overlay_on_image(smooth3, labels3))
    steps.append(("Step3_Fusion", smooth3, edge3, tex3, labels3, mask3, u3))
    # Step 4: Spatial FCM
    seg4 = EEFCM_Step4_Spatial(img, num_clusters=3, alpha=0.6, beta=0.2, gamma=0.2)
    smooth4, edge4, tex4, labels4, mask4, u4 = seg4.segment(tumor_cluster=tumor_cluster_to_use, lambda_=0.6,
                                                            iterations=3)
    mask4 = clean_mask(mask4)
    save_gray_image(os.path.join(output_dir, "mask_step4.png"), mask4)
    save_rgb_image(os.path.join(output_dir, "overlay_step4.png"), overlay_on_image(smooth4, labels4))
    steps.append(("Step4_Spatial", smooth4, edge4, tex4, labels4, mask4, u4))
    # Save soft memberships
    for step_name, _, _, _, _, _, u_soft in steps:
        for i in range(u_soft.shape[0]):
            save_gray_image(os.path.join(output_dir, f"{step_name}_cluster_{i}.png"), u_soft[i].reshape(img.shape))
    # Dice/IoU evaluation if ground-truth exists
    if gt_path and os.path.exists(gt_path):
        gt_mask = imread(gt_path, as_gray=True) > 0.5
        print("\n--- Evaluation Metrics ---")
        for step_name, _, _, _, _, mask, _ in steps:
            dice, iou = compute_metrics(mask, gt_mask)
            print(f"{step_name}: Dice={dice:.4f}, IoU={iou:.4f}")
        print("--------------------------\n")
    # ================== Comparison Plot ==================
    fig, ax = plt.subplots(len(steps), 4, figsize=(20, 4 * len(steps)))
    fig.suptitle(f"EEFCM Pipeline Comparison for {image_name}", fontsize=16)
    for idx, (step_name, smooth, _, _, labels, mask, _) in enumerate(steps):
        # Column 0: Raw Image
        ax[idx, 0].imshow(img, cmap="gray")
        ax[idx, 0].set_title("Raw Image")
        ax[idx, 0].axis("off")

        # Column 1: Mask
        ax[idx, 1].imshow(mask, cmap="gray")
        ax[idx, 1].set_title(f"{step_name} Mask")
        ax[idx, 1].axis("off")
        # Column 2: Labels
        ax[idx, 2].imshow(labels, cmap="jet")
        ax[idx, 2].set_title(f"{step_name} Labels")
        ax[idx, 2].axis("off")
        # Column 3: Overlay
        overlay = overlay_on_image(smooth, labels)
        ax[idx, 3].imshow(overlay)
        ax[idx, 3].set_title(f"{step_name} Overlay")
        ax[idx, 3].axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, "eefcm_comparison_full.png"), dpi=200)
    plt.close(fig)
    print(f"All outputs for {image_name} saved in {output_dir}\n")


def main():
    parser = argparse.ArgumentParser(description="Run EEFCM pipeline on specified brain tumor images.")
    parser.add_argument("image_names", nargs='+', help="One or more image names to process (e.g., Y1, Y100, '10 no').")
    args = parser.parse_args()
    for name in args.image_names:
        image_path = find_image_path_by_name(name)
        if image_path:
            process_image(image_path)
        else:
            print(f"Warning: Could not find an image file for '{name}'. Skipping.")


if __name__ == "__main__":
    main()

