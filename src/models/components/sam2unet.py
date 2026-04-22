# 来源：https://github.com/WZH0120/SAM2-UNet/blob/main/SAM2UNet.py
# 本文件基于上述开源项目，添加了详细中文注释，便于理解SAM2UNet模型结构与实现。
# -------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import hydra
from sam2.build_sam import build_sam2
from loguru import logger
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

hydra.core.global_hydra.GlobalHydra.instance().clear()
# # reinit hydra with a new search path for configs
hydra.initialize_config_module('sam2', version_base='1.2')

class DoubleConv(nn.Module):
    """
    (卷积 => [BN] => ReLU) * 2
    双卷积模块，每次包含卷积、批归一化和ReLU激活，重复两次。
    用于特征提取和通道变换。
    """
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None) -> None:
        """
        参数:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            mid_channels (int, 可选): 中间通道数，默认为out_channels
        """
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x (torch.Tensor): 输入特征，形状为(B, C, H, W)
        返回:
            torch.Tensor: 输出特征，形状为(B, out_channels, H, W)
        """
        return self.double_conv(x)

class Up(nn.Module):
    """
    上采样模块，先进行上采样（双线性插值），再进行双卷积。
    用于U-Net结构中的解码器部分，实现特征图的尺寸恢复和融合。
    """
    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        参数:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
        """
        super().__init__()
        self.up: nn.Upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv: DoubleConv = DoubleConv(in_channels, out_channels, in_channels // 2)
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x1 (torch.Tensor): 上一层解码器特征 (B, C, H, W)
            x2 (torch.Tensor): 编码器对应层特征 (B, C, H, W)
        返回:
            torch.Tensor: 融合后的特征 (B, out_channels, H, W)
        """
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class Adapter(nn.Module):
    """
    适配器模块，对Transformer Block进行前馈调整。
    通过可学习的prompt对输入特征进行调整后再送入原始Block。
    """
    def __init__(self, blk: nn.Module) -> None:
        """
        参数:
            blk (nn.Module): Transformer Block
        """
        super(Adapter, self).__init__()
        self.block: nn.Module = blk
        dim: int = blk.attn.qkv.in_features
        self.prompt_learn: nn.Sequential = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.GELU()
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x (torch.Tensor): 输入特征 (B, N, C)
        返回:
            torch.Tensor: 输出特征 (B, N, C)
        """
        prompt: torch.Tensor = self.prompt_learn(x)
        promped: torch.Tensor = x + prompt
        net: torch.Tensor = self.block(promped)
        return net

class BasicConv2d(nn.Module):
    """
    基础卷积模块：卷积+BN+ReLU。
    用于RFB模块的分支构建。
    """
    def __init__(self, in_planes: int, out_planes: int, kernel_size, stride: int = 1, padding: int = 0, dilation: int = 1) -> None:
        """
        参数:
            in_planes (int): 输入通道数
            out_planes (int): 输出通道数
            kernel_size (int or tuple): 卷积核大小
            stride (int): 步长
            padding (int): 填充
            dilation (int): 膨胀系数
        """
        super(BasicConv2d, self).__init__()
        self.conv: nn.Conv2d = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn: nn.BatchNorm2d = nn.BatchNorm2d(out_planes)
        self.relu: nn.ReLU = nn.ReLU(inplace=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x (torch.Tensor): 输入特征 (B, C, H, W)
        返回:
            torch.Tensor: 输出特征 (B, out_planes, H, W)
        """
        x = self.conv(x)
        x = self.bn(x)
        return x

class RFB_modified(nn.Module):
    """
    改进的RFB（Receptive Field Block）模块。
    通过多分支不同感受野的卷积提取多尺度特征，并融合输出。
    """
    def __init__(self, in_channel: int, out_channel: int) -> None:
        """
        参数:
            in_channel (int): 输入通道数
            out_channel (int): 输出通道数
        """
        super(RFB_modified, self).__init__()
        self.relu: nn.ReLU = nn.ReLU(True)
        self.branch0: nn.Sequential = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1: nn.Sequential = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2: nn.Sequential = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3: nn.Sequential = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat: BasicConv2d = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res: BasicConv2d = BasicConv2d(in_channel, out_channel, 1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x (torch.Tensor): 输入特征 (B, in_channel, H, W)
        返回:
            torch.Tensor: 输出特征 (B, out_channel, H, W)
        """
        x0: torch.Tensor = self.branch0(x)
        x1: torch.Tensor = self.branch1(x)
        x2: torch.Tensor = self.branch2(x)
        x3: torch.Tensor = self.branch3(x)
        x_cat: torch.Tensor = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        x: torch.Tensor = self.relu(x_cat + self.conv_res(x))
        return x

class SAM2UNet(nn.Module):
    """
    SAM2UNet主模型类。
    结合SAM2的Transformer编码器和U-Net解码结构，实现高效的分割任务。
    - 编码器部分冻结参数，仅做特征提取。
    - 通过Adapter模块对每个Block进行prompt调整。
    - RFB模块提取多尺度特征。
    - Up模块逐步上采样并融合特征。
    - 输出主分割图和两个辅助分割图。
    """
    def __init__(self, checkpoint_path: str = None, model_cfg: str = "sam2_hiera_t.yaml", num_classes: int = None) -> None:
        """
        参数:
            checkpoint_path (str, 可选): SAM2权重路径
            model_cfg (str): 配置文件名
        """
        super(SAM2UNet, self).__init__()    
        if checkpoint_path:
            logger.info("init sam2 model with pretrain")
            model = build_sam2(model_cfg, checkpoint_path)
        else:
            logger.info("init sam2 model with random")
            model = build_sam2(model_cfg)
        # 删除不需要的SAM2模块，仅保留主干编码器
        del model.sam_mask_decoder
        del model.sam_prompt_encoder
        del model.memory_encoder
        del model.memory_attention
        del model.mask_downsample
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.image_encoder.neck
        self.encoder: nn.Module = model.image_encoder.trunk
        if checkpoint_path:
            # 冻结编码器参数
            for param in self.encoder.parameters():
                param.requires_grad = False
        # 用Adapter包装每个Block
        blocks: list = []
        for block in self.encoder.blocks:
            blocks.append(
                Adapter(block)
            )
        self.encoder.blocks: nn.Sequential = nn.Sequential(
            *blocks
        )
        channel_list = self.encoder.channel_list
        # RFB多尺度特征提取
        self.rfb1: RFB_modified = RFB_modified(channel_list[-1], 64)
        self.rfb2: RFB_modified = RFB_modified(channel_list[-2], 64)
        self.rfb3: RFB_modified = RFB_modified(channel_list[-3], 64)
        self.rfb4: RFB_modified = RFB_modified(channel_list[-4], 64)
        # U-Net解码器上采样
        self.up1: Up = (Up(128, 64))
        self.up2: Up = (Up(128, 64))
        self.up3: Up = (Up(128, 64))
        self.up4: Up = (Up(128, 64))
        # 辅助输出
        self.side1: nn.Conv2d = nn.Conv2d(64, num_classes, kernel_size=1)
        self.side2: nn.Conv2d = nn.Conv2d(64, num_classes, kernel_size=1)
        self.head: nn.Conv2d = nn.Conv2d(64, num_classes, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        参数:
            x (torch.Tensor): 输入图像 (B, 3, H, W)
        返回:
            tuple: (主分割输出, 辅助输出1, 辅助输出2)，均为torch.Tensor
        """
        x1, x2, x3, x4 = self.encoder(x)
        x1, x2, x3, x4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)
        x = self.up1(x4, x3)
        out1 = F.interpolate(self.side1(x), scale_factor=16, mode='bilinear')
        x = self.up2(x, x2)
        out2 = F.interpolate(self.side2(x), scale_factor=8, mode='bilinear')
        x = self.up3(x, x1)
        out = F.interpolate(self.head(x), scale_factor=4, mode='bilinear')
        return out, out1, out2

if __name__ == "__main__":
    # 测试模型结构与输出尺寸
    with torch.no_grad():
        model: SAM2UNet = SAM2UNet().cuda()
        x: torch.Tensor = torch.randn(1, 3, 352, 352).cuda()
        out, out1, out2 = model(x)
        print(out.shape, out1.shape, out2.shape)