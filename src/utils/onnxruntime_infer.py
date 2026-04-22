import argparse
from ast import arg

import onnxruntime
import numpy as np
import cv2
from scipy.special import expit, softmax
import os
import random
from pathlib import Path
from loguru import logger

class SAM2UNetInfer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.sess = onnxruntime.InferenceSession(args.onnx_model_path)
        self.get_input_details()
        self.get_output_details()

        # save_path
        os.makedirs(args.save_path, exist_ok=True)
        self.save_path = Path(args.save_path)
        # visualize config
        self.n_classes = args.num_classes
        self.colors = [(random.randint(0, 255),
                        random.randint(0, 255),
                        random.randint(0, 255)) for _ in range(self.n_classes + 1)]


    def get_input_details(self) -> None:
        model_inputs = self.sess.get_inputs()
        self.input_names = [model_inputs[i].name for i in range(len(model_inputs))]

        self.input_shape = model_inputs[0].shape
        self.input_height = self.input_shape[2]
        self.input_width = self.input_shape[3]
        logger.info(f"input shape {self.input_shape}")
        
    def get_output_details(self) -> None:
        model_outputs = self.sess.get_outputs()
        self.output_names = [model_outputs[i].name for i in range(len(model_outputs))]


    def prepare_input(self, image: np.ndarray) -> np.ndarray:
        self.img_height, self.img_width = image.shape[:2]

        input_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize input image
        input_img = cv2.resize(input_img, (self.input_width, self.input_height))

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_img = (input_img / 255.0 - mean) / std
        input_img = input_img.transpose(2, 0, 1)
        input_tensor = input_img[np.newaxis, :, :, :].astype(np.float32)

        return input_tensor 

    def infer(self, image: np.ndarray,  out_thresh: float = 0.5) -> np.ndarray:
        
        image = self.prepare_input(image)
        input_data = {self.input_names[0]: image}
        outputs = self.sess.run(self.output_names, input_data)
        pred0 = outputs[0]
        pred_mask = softmax(pred0, axis=1)
        # Convert probabilities to predicted class labels
        pred_mask = pred_mask.argmax(axis=1)

        # import ipdb; ipdb.set_trace()
        mask = cv2.resize(
            pred_mask[0],
            dsize=(self.img_width, self.img_height),
            interpolation=cv2.INTER_NEAREST
        )

        return mask

    def single_infer(self, img_path: str, visualize: bool = False) -> np.ndarray:
        
        image = cv2.imread(img_path)
        mask = self.infer(image)
        
        if visualize:
            gt_path = img_path.replace("images", "masks")
            gt = cv2.imread(gt_path, 0)
            overlay = self.visualize_segmentation(mask, image, gt=gt)
            cv2.imwrite(f'{self.save_path}/{Path(img_path).name}', overlay)

        return mask

    def multi_infer(self, img_folder: str, shuffix: str = "*.png", visualize: bool = False) -> None:
        
        for img_path in Path(img_folder).glob(f'{shuffix}'):
            print(f"handle {img_path.name}")
            mask = self.single_infer(str(img_path), visualize=visualize)
        
        
    def visualize_segmentation(self, segmentation: np.ndarray, image: np.ndarray = None,  alpha: float = 0.8, gt: np.ndarray = None) -> np.ndarray:
        
        # 创建彩色分割结果
        H, W = segmentation.shape
        segmentation_color = np.zeros((H, W, 3), dtype=np.uint8)
        for class_id in range(self.n_classes + 1):
            # if class_id == 0: continue
            segmentation_color[segmentation == class_id] = self.colors[class_id]
        if gt is not None:
            gt_color = np.zeros((H, W, 3), dtype=np.uint8)
            for class_id in range(self.n_classes + 1):
                # if class_id == 0: continue
                gt_color[gt == class_id] = self.colors[class_id]


        if image is not None:
            # 检查图像是否是三通道，若不是则转换为三通道
            if len(image.shape) == 2 or image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # 将分割结果叠加到原始图像
            mask = (segmentation != 0)[:, :, None]  # 形状 (H, W, 1)
            # overlay = image * (1 - mask * alpha) + segmentation_color * (mask * alpha)  # 仅前景着色
            overlay = image * (1 - alpha) + segmentation_color * alpha

        else:
            overlay = segmentation_color

        if gt is not None:
            return np.concat([overlay, gt_color, image], 1)
        else:
            return np.concat([overlay, image], 1)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx_model_path", type=str, default="./sam2unet_multi.onnx",
                    help="path to the checkpoint of sam2-unet")
    parser.add_argument("--save_path", type=str, default='./visual_test_1',
                        help="path to save the predicted masks")
    parser.add_argument("--image_path", type=str, default="/home/guozebin/workspace/sam2unet/dataset/NightCity-segment/test/images", 
                        help="path to the image files for testing")
    parser.add_argument("--num_classes", type=int, default=21, help="num classes for dataset")

    args = parser.parse_args()
    
    infer = SAM2UNetInfer(args)
    
    outputs = infer.multi_infer(args.image_path, visualize=True)