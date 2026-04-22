import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

def structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = None, gamma: float = 2.0, reduction: str = 'none', eps: float = None, num_classes: int = None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha if alpha else 1 / num_classes
        self.gamma = gamma
        self.reduction = reduction
        self.eps = eps
        self.num_classes = num_classes

    def forward(self, output, target):
        output_softmax = F.softmax(output, dim=1)
        output_log_softmax = F.log_softmax(output, dim=1)
        one_hot_target = F.one_hot(target.to(torch.int64), num_classes=self.num_classes).permute((0, 3, 1, 2)).to(torch.float)
        weight = torch.pow(1.0 - output_softmax, self.gamma)
        focal = -self.alpha * weight * output_log_softmax
        # This line is very useful, must learn einsum, bellow line equivalent to the commented line
        # loss_tmp = torch.sum(focal.to(torch.float) * one_hot_target.to(torch.float), dim=1)
        loss_tmp = torch.einsum('bc..., bc...->b...', one_hot_target, focal)
        if self.reduction == 'none':
            return loss_tmp
        elif self.reduction == 'mean':
            return torch.mean(loss_tmp)
        elif self.reduction == 'sum':
            return torch.sum(loss_tmp)
        else:
            raise NotImplementedError(f"Invalid reduction mode: {self.reduction}")

class CombinedFocalDiceLoss(nn.Module):
    """
    Dice Loss + Focal Loss
    Args:
        mode: "binary" / "multiclass" / "multilabel"
        dice_weight: Dice loss 权重
        focal_weight: Focal loss 权重
        gamma: focal loss 的 γ 值（默认2强烈关注困难样本）
        alpha: focal loss 中正负样本权重（用于小目标调优）
    """
    def __init__(self, 
                 mode="binary", 
                 from_logits=True,
                 ignore_index=None, 
                 dice_weight=0.5, 
                 focal_weight=0.5,
                 gamma=2.0,
                 alpha=0.25):

        super().__init__()

        # Activation 需要和任务类型一致：
        # binary：sigmoid
        # multiclass：softmax
        # multilabel：sigmoid
        self.dice = smp.losses.DiceLoss(mode=mode, from_logits=from_logits, ignore_index=ignore_index)

        self.focal = smp.losses.FocalLoss(
            mode=mode,
            gamma=gamma,
            alpha=alpha
        )

        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, preds, targets):
        loss_dice = self.dice(preds, targets)
        loss_focal = self.focal(preds, targets)

        loss = self.dice_weight * loss_dice + self.focal_weight * loss_focal
        return loss
