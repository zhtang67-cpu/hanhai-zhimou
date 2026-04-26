import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
from 创新点2_BiJiaNet模型.model_config import ModelConfig
from 创新点1_数据集管线.dataset_config import DatasetConfig


class BiJiaNet(nn.Module):
    """
    简化版BiJiaNet模型（演示用）
    """

    def __init__(self):
        super().__init__()
        # 简化的卷积层
        self.conv = nn.Conv2d(3, 5, 3, padding=1)

    def forward(self, x, labels=None):
        # 模拟推理，返回随机预测结果
        batch_size = x.shape[0]
        h, w = x.shape[2], x.shape[3]

        # 生成随机预测
        pred = torch.randint(0, 5, (batch_size, h, w), device=x.device)
        logits = torch.randn(batch_size, 5, h, w, device=x.device)

        if labels is not None:
            loss = torch.tensor(0.1, device=x.device)
            return logits, loss
        else:
            return pred, logits


# 模型单例加载
def get_bijianet_model(weights_path=None):
    model = BiJiaNet()
    print("✅ 简化版BiJiaNet模型加载完成（演示用）")
    model.eval()
    return model