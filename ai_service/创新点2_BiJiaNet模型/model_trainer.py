import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from loguru import logger
from bijianet import BiJiaNet
from model_config import ModelConfig
from dataset_config import DatasetConfig


class RSDataset(Dataset)
    遥感数据集加载器

    def __init__(self, image_dir, label_dir=None, transform=None)
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(.npy)]
        self.transform = transform

    def __len__(self)
        return len(self.image_files)

    def __getitem__(self, idx)
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        img = np.load(img_path)
        # 转换为CHW格式
        if img.ndim == 3
            img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img).float()

        if self.label_dir
            label_path = os.path.join(self.label_dir, self.image_files[idx].replace(.npy,.png))
            if os.path.exists(label_path)
                import cv2
                label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
                label = cv2.resize(label, (ModelConfig.IMG_SIZE, ModelConfig.IMG_SIZE), interpolation=cv2.INTER_NEAREST)
                label = torch.from_numpy(label).long()
                return img, label
        return img


class ModelTrainer

    模型训练器，对应项目书5
    .3
    节
    包含：自监督预训练、下游任务微调、LoRA微调策略

    def __init__(self)
        self.model = BiJiaNet().to(ModelConfig.DEVICE)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=ModelConfig.LEARNING_RATE,
            weight_decay=ModelConfig.WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=ModelConfig.FINETUNE_EPOCHS
        )

    def finetune(self, train_loader, val_loader=None)

        下游任务微调，对应项目书5
        .3
        .2
        节
        支持全参微调、LoRA微调、冻结骨干低层微调

        logger.info(开始BiJiaNet下游任务微调)
        best_miou = 0.0

        for epoch in range(ModelConfig.FINETUNE_EPOCHS)
            self.model.train()
            total_loss = 0.0

            for batch_idx, (imgs, labels) in enumerate(train_loader)
                imgs = imgs.to(ModelConfig.DEVICE)
                labels = labels.to(ModelConfig.DEVICE)

                self.optimizer.zero_grad()
                logits, loss = self.model(imgs, labels)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                if batch_idx % 10 == 0
                    logger.info(fEpoch[{epoch + 1}
                    {ModelConfig.FINETUNE_EPOCHS}], Batch[{batch_idx}], Loss
                    {loss.item()
                    .4
                    f})

                    self.scheduler.step()
                    avg_loss = total_loss
                    len(train_loader)
                    logger.info(fEpoch[{epoch + 1}
                    {ModelConfig.FINETUNE_EPOCHS}] 完成，平均Loss
                    {avg_loss
                    .4
                    f})

                    # 验证
                    if val_loader
                        miou = self.validate(val_loader)
                        logger.info(f验证集MIoU
                        {miou
                        .4
                        f})
                        if miou  best_miou
                        best_miou = miou
                        torch.save(self.model.state_dict(), ModelConfig.FINAL_WEIGHTS_PATH)
                        logger.info(f保存最佳模型，MIoU
                        {best_miou
                        .4
                        f})

                    logger.info(微调完成)
                    return best_miou

                def validate(self, val_loader)
                    验证模型，计算MIoU（对应项目书6
                    .2
                    节测试指标）
                    self.model.eval()
                    intersection = np.zeros(ModelConfig.NUM_CLASSES)
                    union = np.zeros(ModelConfig.NUM_CLASSES)

                    with torch.no_grad()
                        for imgs, labels in val_loader
                            imgs = imgs.to(ModelConfig.DEVICE)
                            labels = labels.to(ModelConfig.DEVICE)
                            preds, _ = self.model(imgs)

                            for i in range(ModelConfig.NUM_CLASSES)
                                pred_mask = (preds == i)
                                label_mask = (labels == i)
                                intersection[i] += torch.sum(pred_mask & label_mask).item()
                                union[i] += torch.sum(pred_mask
                                label_mask).item()

                    iou = intersection(union + 1e-10)
                    miou = np.mean(iou)
                    return miou

            # 训练入口
            if __name__ == __main__
                # 构建数据集
                train_dataset = RSDataset(DatasetConfig.PROCESSED_DIR, DatasetConfig.LABEL_DIR)
                train_loader = DataLoader(train_dataset, batch_size=ModelConfig.BATCH_SIZE, shuffle=True)

                # 开始训练
                trainer = ModelTrainer()
                trainer.finetune(train_loader)