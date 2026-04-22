import torchvision.transforms.functional as F
import numpy as np
import random
import torch
import os
from PIL import Image
from torch.utils.data import Dataset
from os.path import splitext, isfile, join
from multiprocessing import Pool
from loguru import logger
from tqdm import tqdm
from functools import partial
from typing import Optional
from collections import OrderedDict, Counter
import albumentations as A
import cv2
    
import matplotlib.pyplot as plt

# Simple function to overlay mask on image for visualization
def overlay_mask(image, mask, alpha=0.5, color=(0, 1, 0)): # Green overlay
    # Convert mask to 3 channels if needed, ensure boolean type
    mask_overlay = np.zeros_like(image, dtype=np.uint8)
    # Create a color overlay where mask is > 0
    mask_overlay[mask > 0] = (np.array(color) * 255).astype(np.uint8)

    # Blend image and overlay
    overlayed_image = cv2.addWeighted(image, 1, mask_overlay, alpha, 0)
    return overlayed_image


def visualize_segmentation(dataset, idx=0, samples=3):
    # Make a copy of the transform list to modify for visualization
    if isinstance(dataset.transform, A.Compose):
        vis_transform_list = [
            t for t in dataset.transform
            if not isinstance(t, (A.Normalize, A.ToTensorV2))
        ]
        vis_transform = A.Compose(vis_transform_list)
    else:
        print("Warning: Could not automatically strip Normalize/ToTensor for visualization.")
        vis_transform = dataset.transform

    figure, ax = plt.subplots(samples + 1, 2, figsize=(8, 4 * (samples + 1)))

    # --- Get the original image and mask --- #
    original_transform = dataset.transform
    dataset.transform = None # Temporarily disable for raw data access
    image, mask = dataset[idx]
    dataset.transform = original_transform # Restore

    # Display original
    ax[0, 0].imshow(image)
    ax[0, 0].set_title("Original Image")
    ax[0, 0].axis("off")
    ax[0, 1].imshow(mask, cmap='gray') # Show mask directly
    ax[0, 1].set_title("Original Mask")
    ax[0, 1].axis("off")
    # ax[0, 1].imshow(overlay_mask(image, mask)) # Or show overlay
    # ax[0, 1].set_title("Original Overlay")

    # --- Apply and display augmented versions --- #
    for i in range(samples):
        # Apply the visualization transform
        if vis_transform:
            augmented = vis_transform(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']
        else:
            aug_image, aug_mask = image, mask # Should not happen normally

        # Display augmented image and mask
        ax[i + 1, 0].imshow(aug_image)
        ax[i + 1, 0].set_title(f"Augmented Image {i+1}")
        ax[i + 1, 0].axis("off")

        ax[i + 1, 1].imshow(aug_mask, cmap='gray') # Show mask directly
        ax[i + 1, 1].set_title(f"Augmented Mask {i+1}")
        ax[i + 1, 1].axis("off")
        # ax[i+1, 1].imshow(overlay_mask(aug_image, aug_mask)) # Or show overlay
        # ax[i+1, 1].set_title(f"Augmented Overlay {i+1}")


    plt.tight_layout()
    plt.savefig("debug_label.png")


def load_mask(filename):
    mask = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
    return mask

def unique_mask_values(mask_file):
    mask = load_mask(mask_file)
    if mask.ndim == 2:
        return np.unique(mask)
    else:
        raise ValueError(f'Loaded masks should have 2 dimensions, found {mask.ndim}')


class FoundationDataset(Dataset):
    """
    用于训练和验证的数据集类。
    """
    def __init__(self, image_root: str, gt_root: str, size: int, mode: str, mask_values: list = None, 
                 use_cache: bool = True, cache_size: Optional[int] = None) -> None:
        """
        参数：
            image_root (str): 图像文件夹路径
            gt_root (str): 标签文件夹路径
            size (int): 图像缩放尺寸
            mode (str): 模式（'train' 或其他）
            mask_values (list): 掩码值列表
            use_cache (bool): 是否启用缓存，默认为True
            cache_size (int, optional): 缓存大小（LRU缓存的最大条目数），None表示不限制
        """
        self.images = [join(image_root, f) for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [join(gt_root, f) for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        if mask_values is None:
            logger.info('Scanning mask files to determine unique values')
            with Pool() as p:
                unique = list(tqdm(
                    p.imap(partial(unique_mask_values), self.gts),
                    total=len(self.gts)
                ))

            # 合并统计
            label_image_count = Counter()
            for labels in unique:
                for l in labels:
                    label_image_count[l] += 1

            logger.info("标签出现的图像数量统计如下：")
            for label, count in sorted(label_image_count.items()):
                logger.info(f"标签 {label}: {count} 张图像")

            self.mask_values = list(sorted(np.unique(np.concatenate(unique), axis=0).tolist()))
        else:
            self.mask_values = mask_values

        logger.info(f"mask classes values {self.mask_values}")
        
        # 缓存设置
        self.use_cache = use_cache
        self.cache_size = cache_size
        self._image_cache = self._create_cache() if use_cache else None
        self._label_cache = self._create_cache() if use_cache else None
        if use_cache:
            logger.info(f"启用缓存机制，缓存大小限制: {cache_size if cache_size else '无限制'}")
        
        # Transform设置
        if mode == 'train':

            self.transform = A.Compose([
                # Resize shortest side of image and mask to TARGET_SIZE * 2, maintaining aspect ratio
                A.SmallestMaxSize(max_size=size, p=1.0),
                # Take a random crop
                A.RandomCrop(height=size, width=size, p=1.0),
                # Apply one of 8 random symmetries (flips/rotations)
                A.SquareSymmetry(p=1.0), # Replaces Horizontal/Vertical Flips
                # Optional: Further rotation if SquareSymmetry isn't sufficient or desired
                # A.Rotate(limit=30, p=0.3),
                # Optional: Image-only transforms (applied only to image)
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
                A.Perspective(p=0.5),
                # --- Framework-specific steps ---
                # Normalize image (mask is not normalized)
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                # Convert image and mask to PyTorch tensors
                A.ToTensorV2(),
            ])

        else:

            self.transform = A.Compose([
                A.SmallestMaxSize(max_size=size, p=1.0),
                A.CenterCrop(height=size, width=size, p=1.0),
                # No random cropping or geometric transforms
                # Normalize image
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                # Convert image to PyTorch tensor
                A.ToTensorV2(),
            ])

    def _create_cache(self):
        """创建缓存字典（LRU或普通字典）"""
        return OrderedDict() if self.cache_size is not None else {}

    def _get_cached_item(self, idx: int, cache: dict, loader_func, *loader_args):
        """
        从缓存获取或加载数据项的辅助方法。
        
        参数：
            idx (int): 索引
            cache (dict): 缓存字典
            loader_func: 加载函数
            *loader_args: 加载函数的参数
        
        返回：
            加载的数据项
        """
        if self.use_cache and cache is not None and idx in cache:
            item = cache[idx]
            # 如果是OrderedDict，移动到末尾（标记为最近使用）
            if isinstance(cache, OrderedDict):
                cache.move_to_end(idx)
            return item
        
        # 从磁盘加载
        item = loader_func(*loader_args)
        
        if self.use_cache and cache is not None:
            if self.cache_size is not None and isinstance(cache, OrderedDict):
                # LRU缓存：如果达到上限，删除最旧的项
                if len(cache) >= self.cache_size:
                    cache.popitem(last=False)
                cache[idx] = item
                cache.move_to_end(idx)
            else:
                # 无限制缓存
                cache[idx] = item
        
        return item

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定索引的数据样本。
        参数：
            idx (int): 索引
        返回：
            tuple: (image_tensor, label_tensor)
        """
        image = self._get_cached_item(
            idx, self._image_cache, self.rgb_loader, self.images[idx]
        )
        mask = self._get_cached_item(
            idx, self._label_cache, self.gt_loader, self.gts[idx]
        )
        # Apply Albumentations transforms
        if self.transform:
            # Pass both image and mask
            augmented = self.transform(image=image, mask=mask)
            # Extract results
            image = augmented['image']
            mask = augmented['mask']
        return image, mask

    def __len__(self) -> int:
        """
        返回数据集的大小。
        """
        return len(self.images)
    
    def clear_cache(self) -> None:
        """
        清空缓存以释放内存。
        """
        if self.use_cache:
            self._image_cache.clear()
            self._label_cache.clear()
            logger.info("缓存已清空")
    
    def get_cache_info(self) -> dict:
        """
        获取缓存信息。
        返回：
            dict: 包含缓存统计信息的字典
        """
        if self.use_cache:
            return {
                'image_cache_size': len(self._image_cache),
                'label_cache_size': len(self._label_cache),
                'max_cache_size': self.cache_size,
                'total_samples': len(self.images)
            }
        else:
            return {'cache_enabled': False}

    def rgb_loader(self, path: str) -> Image.Image:
        """
        以RGB模式加载图像。
        参数：
            path (str): 图像路径
        返回：
            Image.Image: RGB图像
        """
        image =  cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def gt_loader(self, path: str) -> Image.Image:
        """
        以灰度模式加载标签。
        参数：
            path (str): 标签路径
        返回：
            Image.Image: 灰度图像
        """
        mask =  cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        mask_remap = np.zeros_like(mask)
        # remap
        for i, v in enumerate(self.mask_values):
            mask_remap[mask == v] = i
        return mask_remap   

if __name__ == "__main__":
    dataset = FoundationDataset(image_root="/home/guozebin/workspace/sam2unet/dataset/NightCity-segment/train/images", 
                        gt_root="/home/guozebin/workspace/sam2unet/dataset/NightCity-segment/train/masks", 
                        size=512, 
                        mode="train")
    visualize_segmentation(dataset)