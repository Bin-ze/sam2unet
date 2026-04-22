import torch
import onnx
import onnxsim
from typing import Tuple

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from src.models.components.sam2unet import SAM2UNet
from src.models.sam2_module import SAM2LitModule

def export_ckpt_to_onnx(
    ckpt_path: str,
    onnx_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 3, 1024, 1024),
    model_cfg: str = "sam2_hiera_t.yaml",
    num_classes: int = None, 
    opset_version: int = 17,
    simplify: bool = True
) -> None:
    """
    将ckpt权重模型导出为ONNX文件。
    参数：
        ckpt_path (str): ckpt权重文件路径
        onnx_path (str): 导出ONNX文件保存路径
        input_shape (tuple): 输入张量形状，默认(1, 3, 1024, 1024)
        model_cfg (str): 模型配置文件名
        opset_version (int): ONNX导出opset版本
        simplify (bool): 是否简化ONNX模型
    """
    # 加载模型
    net = SAM2UNet(checkpoint_path=None, model_cfg=model_cfg, num_classes=num_classes).cpu()
    model = SAM2LitModule(net=net, optimizer=None, scheduler=None)
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    # import ipdb; ipdb.set_trace()
    model.load_state_dict(state_dict['state_dict'], strict=True)
    model.eval()

    # 构造输入
    dummy_input = torch.rand(*input_shape)

    # 导出ONNX
    torch.onnx.export(
        model.net,
        dummy_input,
        onnx_path,
        input_names=["images"],
        output_names=["out", "out1", "out2"],
        dynamic_axes=None,
        opset_version=opset_version,
        verbose=False,
        do_constant_folding=True,
    )

    # 简化ONNX
    if simplify:
        onnx_model = onnx.load(onnx_path)
        input_shapes = {"images": input_shape} if simplify else None
        onnx_model_simplify, check = onnxsim.simplify(onnx_model, test_input_shapes=input_shapes)
        onnx.save(onnx_model_simplify, onnx_path)
        print(f"ONNX模型简化结果: {check}")
    print(f"已导出ONNX模型到: {onnx_path}")


# 示例用法：
# export_ckpt_to_onnx("./sam2unet/logs/train/runs/2025-07-25_11-49-06/checkpoints/last.ckpt", "sam2unet.onnx", (1, 3, 1024, 1024))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="将ckpt权重模型导出为ONNX文件")
    parser.add_argument('--ckpt_path', type=str, required=True, help='ckpt权重文件路径')
    parser.add_argument('--onnx_path', type=str, required=True, help='导出ONNX文件保存路径')
    parser.add_argument('--input_shape', type=int, nargs=4, default=[1, 3, 1024, 1024], help='输入张量形状，默认(1, 3, 1024, 1024)')
    parser.add_argument('--model_cfg', type=str, default='sam2_hiera_t.yaml', help='模型配置文件名')
    parser.add_argument('--num_classes', type=int, default=21, help='dataset num classes')
    parser.add_argument('--opset_version', type=int, default=17, help='ONNX导出opset版本')
    parser.add_argument('--simplify', action='store_true', help='是否简化ONNX模型')

    args = parser.parse_args()

    export_ckpt_to_onnx(
        ckpt_path=args.ckpt_path,
        onnx_path=args.onnx_path,
        input_shape=tuple(args.input_shape),
        model_cfg=args.model_cfg,
        num_classes=args.num_classes,
        opset_version=args.opset_version,
        simplify=args.simplify
    )
