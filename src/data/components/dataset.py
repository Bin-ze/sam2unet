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


class ToTensor(object):
    """
    将图像和标签转换为Tensor。
    """
    def __call__(self, data: dict) -> dict:
        image, label = data['image'], data['label']
        return {'image': F.to_tensor(image), 'label': F.to_tensor(label)}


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
        return {'image': F.resize(image, self.size), 'label': F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)}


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
    

class FullDataset(Dataset):
    """
    用于训练和验证的数据集类。
    """
    def __init__(self, image_root: str, gt_root: str, size: int, mode: str) -> None:
        """
        参数：
            image_root (str): 图像文件夹路径
            gt_root (str): 标签文件夹路径
            size (int): 图像缩放尺寸
            mode (str): 模式（'train' 或其他）
        """
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定索引的数据样本。
        参数：
            idx (int): 索引
        返回：
            dict: 包含'image'和'label'的字典
        """
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])
        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data['image'], data['label']

    def __len__(self) -> int:
        """
        返回数据集的大小。
        """
        return len(self.images)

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

    def binary_loader(self, path: str) -> Image.Image:
        """
        以灰度模式加载标签。
        参数：
            path (str): 标签路径
        返回：
            Image.Image: 灰度图像
        """
        with open(path, 'rb') as f:
            img = Image.open(f).convert('L')
            arr = np.array(img).astype(np.float32)
            # 判断值是否在0~1之间，如果是就放大到255
            if arr.max() <= 1.0:
                arr *= 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode='L')

class TestDataset:
    """
    用于测试的数据集类。
    """
    def __init__(self, image_root: str, gt_root: str, size: int) -> None:
        """
        参数：
            image_root (str): 图像文件夹路径
            gt_root (str): 标签文件夹路径
            size (int): 图像缩放尺寸
        """
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        self.gt_transform = transforms.ToTensor()
        self.size = len(self.images)
        self.index = 0

    def load_data(self) -> tuple[object, np.ndarray, str]:
        """
        加载当前索引的数据。
        返回：
            tuple: (image, gt, name)
                image (Tensor): 处理后的图像，形状为(1, C, H, W)
                gt (np.ndarray): 标签数组
                name (str): 图像文件名
        """
        image = self.rgb_loader(self.images[self.index])
        image = self.transform(image).unsqueeze(0)

        gt = self.binary_loader(self.gts[self.index])
        gt = np.array(gt)

        name = self.images[self.index].split('/')[-1]

        self.index += 1
        return image, gt, name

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

    def binary_loader(self, path: str) -> Image.Image:
        """
        以灰度模式加载标签。
        参数：
            path (str): 标签路径
        返回：
            Image.Image: 灰度图像
        """
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')