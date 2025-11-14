from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric

from torchmetrics.classification.accuracy import Accuracy
from torchmetrics.segmentation import MeanIoU

from src.models.components.loss import FocalLoss
import segmentation_models_pytorch as smp

class SAM2LitModule(LightningModule):
    """Example of a `LightningModule` for MNIST classification.

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.
    # This hook is called on every process when using DDP.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def predict_step(self, batch, batch_idx):
    # The complete predict step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        num_classes: int = 2,
        compile: bool = False,
    ) -> None:
        """Initialize a `MNISTLitModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.net = net

        # loss function
        # self.criterion = FocalLoss(alpha=0.05, reduction='mean', num_classes=num_classes) #nn.CrossEntropyLoss(ignore_index=255)

        self.criterion = smp.losses.DiceLoss(smp.losses.MULTICLASS_MODE, from_logits=True)

        # metric objects for calculating and averaging accuracy across batches
        self.train_acc = MeanIoU(num_classes=num_classes, input_format="index", per_class=True) #BinaryJaccardIndex() #Accuracy(task="binary", num_classes=num_classes)
        self.val_acc = MeanIoU(num_classes=num_classes, input_format="index", per_class=True) #BinaryJaccardIndex() #Accuracy(task="binary", num_classes=num_classes)
        self.test_acc = MeanIoU(num_classes=num_classes, input_format="index", per_class=True) #BinaryJaccardIndex() #Accuracy(task="binary", num_classes=num_classes)

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # for tracking best so far validation accuracy
        self.val_acc_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the model `self.net`.

        :param x: A tensor of images.
        :return: A tensor of logits.
        """
        return self.net(x)


    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_acc_best.reset()

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a single model step on a batch of data.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target labels.

        :return: A tuple containing (in order):
            - A tensor of losses.
            - A tensor of predictions.
            - A tensor of target labels.
        """
        x, y = batch
        # if y.sum() > 0:
        #     import ipdb; ipdb.set_trace()
        pred0, pred1, pred2 = self.forward(x)
        loss0 = self.criterion(pred0, y)
        loss1 = self.criterion(pred1, y)
        loss2 = self.criterion(pred2, y)
        loss = loss0.contiguous() + loss1.contiguous() + loss2.contiguous()

        # Apply softmax to get probabilities for multi-class segmentation
        pred_mask = pred0.softmax(dim=1)
        # Convert probabilities to predicted class labels
        pred_mask = pred_mask.argmax(dim=1)

        return loss, pred_mask, y

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Perform a single training step on a batch of data from the training set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        :return: A tensor of losses between model predictions and targets.
        """
        loss, preds, targets = self.model_step(batch)
        # import ipdb; ipdb.set_trace()
        # update and log metrics
        self.train_loss(loss)
        ious = self.train_acc(preds.long(), targets.long())
        valid_ious = ious[ious >= 0]  # 去掉 -1
        mean_iou = valid_ious.mean() if len(valid_ious) > 0 else torch.tensor(0.0, device=ious.device)

        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/miou", mean_iou, on_step=True, on_epoch=True, prog_bar=True)
        for i, iou in enumerate(ious):
            self.log(f"train/miou_class_{i}", 0 if iou < 0 else iou, on_step=True, on_epoch=True, prog_bar=True)

        # self.log("train/miou", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)

        # return loss or backpropagation will fail
        return loss

    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        pass

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)

        # update and log metrics
        self.val_loss(loss)

        ious = self.val_acc(preds.long(), targets.long())  # [num_classes]
        valid_ious = ious[ious >= 0]  # 去掉 -1
        mean_iou = valid_ious.mean() if len(valid_ious) > 0 else torch.tensor(0.0, device=ious.device)

        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/miou", mean_iou, on_step=False, on_epoch=True, prog_bar=True)
        for i, iou in enumerate(ious):
            self.log(f"val/miou_class_{i}", 0 if iou < 0 else iou, on_step=True, on_epoch=True, prog_bar=True)

        # self.log("val/loss", self.val_loss, on_step=True, on_epoch=True, prog_bar=True)
        # self.log("val/miou", self.val_acc, on_step=True, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        ious = self.val_acc.compute()  # get current val acc
        valid_ious = ious[ious >= 0]
        mean_iou = valid_ious.mean() if len(valid_ious) > 0 else torch.tensor(0.0, device=ious.device)
        self.val_acc_best(mean_iou)
        self.log("val/miou_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

        # acc = self.val_acc.compute()  # get current val acc
        # self.val_acc_best(acc)  # update best so far val acc
        # # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # # otherwise metric would be reset by lightning after each epoch
        # self.log("val/miou_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)

        # update and log metrics
        self.test_loss(loss)

        ious = self.val_acc(preds.long(), targets.long())  # [num_classes]
        valid_ious = ious[ious >= 0]  # 去掉 -1
        mean_iou = valid_ious.mean() if len(valid_ious) > 0 else torch.tensor(0.0, device=ious.device)

        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/miou", mean_iou, on_step=False, on_epoch=True, prog_bar=True)
        for i, iou in enumerate(ious):
            self.log(f"test/miou_class_{i}", 0 if iou < 0 else iou, on_step=True, on_epoch=True, prog_bar=True)

        # self.test_acc(preds.long(), targets.long())
        # self.log("test/loss", self.test_loss, on_step=True, on_epoch=True, prog_bar=True)
        # self.log("test/miou", self.test_acc, on_step=True, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


if __name__ == "__main__":
    _ = SAM2LitModule(None, None, None, None, None)