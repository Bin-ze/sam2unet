import torchvision.transforms.functional as F
import numpy as np
import random
import torch
import os
from PIL import Image
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from os.path import splitext, isfile, join
from multiprocessing import Pool
from loguru import logger
from tqdm import tqdm
from functools import partial
from typing import Optional
from collections import OrderedDict

class ToTensor(object):
    """
    将图像和标签转换为Tensor。
    """
    def __call__(self, data: dict) -> dict:
        image, label = data['image'], data['label']
        return {'image': F.to_tensor(image), 'label': torch.from_numpy(np.array(label)).long()}


class Resize(object):
    """
    调整图像和标签的尺寸。
    """
    def __init__(self, size: tuple[int, int]) -> None:
        """
        参数：
            size (tuple): 目标尺寸 (高度, 宽度)
        """
        self.size = size

    def __call__(self, data: dict) -> dict:
        image, label = data['image'], data['label']
        return {'image': F.resize(image, self.size), 'label': F.resize(label, self.size, interpolation=InterpolationMode.NEAREST)}


class RandomHorizontalFlip(object):
    """
    随机水平翻转图像和标签。
    """
    def __init__(self, p: float = 0.5) -> None:
        """
        参数：
            p (float): 翻转概率
        """
        self.p = p

    def __call__(self, data: dict) -> dict:
        image, label = data['image'], data['label']
        if random.random() < self.p:
            return {'image': F.hflip(image), 'label': F.hflip(label)}
        return {'image': image, 'label': label}


class RandomVerticalFlip(object):
    """
    随机垂直翻转图像和标签。
    """
    def __init__(self, p: float = 0.5) -> None:
        """
        参数：
            p (float): 翻转概率
        """
        self.p = p

    def __call__(self, data: dict) -> dict:
        image, label = data['image'], data['label']
        if random.random() < self.p:
            return {'image': F.vflip(image), 'label': F.vflip(label)}
        return {'image': image, 'label': label}


class Normalize(object):
    """
    对图像进行归一化处理。
    """
    def __init__(self, mean: list[float] = [0.485, 0.456, 0.406], std: list[float] = [0.229, 0.224, 0.225]) -> None:
        """
        参数：
            mean (list): 均值
            std (list): 方差
        """
        self.mean = mean
        self.std = std

    def __call__(self, sample: dict) -> dict:
        image, label = sample['image'], sample['label']
        image = F.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}
    

def load_mask(filename):
    mask = Image.open(filename).convert('L')
    return mask


def unique_mask_values(mask_file):
    mask = np.asarray(load_mask(mask_file))
    if mask.ndim == 2:
        return np.unique(mask)
    else:
        raise ValueError(f'Loaded masks should have 2 dimensions, found {mask.ndim}')


class FullDataset(Dataset):
    """
    用于训练和验证的数据集类。
    """
    def __init__(self, image_root: str, gt_root: str, size: int, mode: str, mask_values: list = [0, 1], 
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
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)

        if mask_values is None:
            logger.info('Scanning mask files to determine unique values')
            with Pool() as p:
                unique = list(tqdm(
                    p.imap(partial(unique_mask_values), self.gts),
                    total=len(self.gts)
                ))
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
            self.transform = transforms.Compose([
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                Resize((size, size)),
                ToTensor(),
                Normalize()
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
        if self.use_cache and idx in cache:
            item = cache[idx]
            # 如果是OrderedDict，移动到末尾（标记为最近使用）
            if isinstance(cache, OrderedDict):
                cache.move_to_end(idx)
            return item
        
        # 从磁盘加载
        item = loader_func(*loader_args)
        
        if self.use_cache:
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
        label = self._get_cached_item(
            idx, self._label_cache, self.gt_loader, self.gts[idx]
        )
        
        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data['image'], data['label']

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
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def gt_loader(self, path: str) -> Image.Image:
        """
        以灰度模式加载标签。
        参数：
            path (str): 标签路径
        返回：
            Image.Image: 灰度图像
        """
        with open(path, 'rb') as f:
            mask = Image.open(f).convert('L')
            mask = np.array(mask).astype(np.uint8)
            # remap
            for i, v in enumerate(self.mask_values):
                mask[mask == v] = i
            return Image.fromarray(mask, mode='L')      
