#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   predict.py
@Time    :   2024/12/28 17:51:24
@Author  :   Bin-ze 
@Version :   1.0
@Desc    :  Description of the script or module goes here. 
'''
import cv2
import torch
import torch.nn.functional as F

from PIL import Image
import hydra

import numpy as np

def load_config(config_path="configs", config_name="pred"):
    """
    手动加载 Hydra 配置
    """
    hydra.initialize(config_path=config_path)
    cfg = hydra.compose(config_name=config_name)
    return cfg

class Infer():
    def __init__(self, seg_model_path, image_size: int = 1024):
        '''
        model_path[str]:
        '''
        # instance seg model 
        cfg = load_config()
        self.seg = hydra.utils.instantiate(cfg.model)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.seg.to(device=self.device)
        state_dict = torch.load(seg_model_path, weights_only=False, map_location=self.device)
        self.seg.load_state_dict(state_dict['state_dict'])
        self.seg.eval()

        self.image_size = image_size

        self.n_classes  = self.seg.hparams.num_classes
        # palette is a list of color tuples, which is used for visualization.
        self.colors = np.random.randint(0, 255, (self.n_classes, 3), dtype=np.uint8)

    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        input_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Resize input image
        input_img = cv2.resize(input_img, (self.image_size, self.image_size))

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_img = (input_img / 255.0 - mean) / std
        input_img = input_img.transpose(2, 0, 1)
        input_tensor = input_img[np.newaxis, :, :, :].astype(np.float32)

        return torch.from_numpy(input_tensor)

    def predict_img(self, 
                    net,
                    full_img,
                    device,
                    out_threshold=0.5):
        img = self.prepare_input(full_img)
        img = img.to(device=device, dtype=torch.float32)

        with torch.no_grad():
            output = net(img)[0].cpu()
            if self.n_classes > 1:
                mask = output.argmax(dim=1)
            else:
                mask = torch.sigmoid(output) > out_threshold

        mask = mask.long().squeeze().numpy()

        mask = cv2.resize(
            mask,
            dsize=(full_img.shape[1], full_img.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        return mask

    def segmentation(self, img_path):

        img = cv2.imread(img_path)
        mask = self.predict_img(net=self.seg,
                           full_img=img,
                           device=self.device)
        return mask, img
    
    def visualize_segmentation(self, segmentation, image=None, alpha=0.7, save_path=None):

        # 创建彩色分割结果
        H, W = segmentation.shape
        segmentation_color = np.zeros((H, W, 3), dtype=np.uint8)
        for class_id in range(self.n_classes):
            segmentation_color[segmentation == class_id] = self.colors[class_id]

        if image is not None:
            # 检查图像是否是三通道，若不是则转换为三通道
            if len(image.shape) == 2 or image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # 将分割结果叠加到原始图像
            overlay = image * (1 - alpha) + segmentation_color * alpha
        else:
            overlay = segmentation_color

        # 显示或保存结果
        if save_path:
            cv2.imwrite(save_path, overlay)
        else:
            cv2.imshow("Segmentation Result", overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows() 

    def __call__(self, img_path: str, render_mode: str = 'hybrid', save_path: str = './'):
        mask, img = self.segmentation(str(img_path))
        
        if render_mode == 'hybrid':
            image = np.array(img)[..., ::-1]
        else:
            image = None
        self.visualize_segmentation(mask, image, save_path=f'{save_path}/{img_path.name}')

if __name__ == '__main__':
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-seg_model_path", type=str,
                        default="/home/guozebin/workspace/sam2unet/logs/train/runs/2025-11-16_10-23-36/checkpoints/epoch_029.ckpt", help="yolo model ckpt path")
    parser.add_argument("-p", type=str,
                        default='/home/guozebin/workspace/sam2unet/dataset/CamVid/val/images', help="infer images path")
    parser.add_argument("-save_path", type=str,
                        default='./visual_hybrid1', help="infer images path")
    parser.add_argument("-render_mode", type=str,
                        default='hybrid', help="render mode [other, hybrid]")                   
    args = parser.parse_args()
    
    if not Path(args.save_path).exists():
        Path(args.save_path).mkdir(exist_ok=True, parents=True)

    # 实例化推理器
    infer = Infer(args.seg_model_path)
    # 推理图像

    if Path(args.p).is_dir():
        i = 0 
        for img_path in Path(args.p).glob("*.png"):
            i += 1
            infer(img_path, args.render_mode, args.save_path)
    else:
        infer(args.p)
