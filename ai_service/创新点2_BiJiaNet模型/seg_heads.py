import torch
import torch.nn as nn
import torch.nn.functional as F

class UperNetHead(nn.Module):
    """UperNet分割头，对应报告4.3.6节"""
    def __init__(self, in_channels=[96, 192, 384, 768], num_classes=5, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        # 金字塔池化模块PPM
        self.ppm = nn.ModuleList()
        for pool_scale in pool_scales:
            self.ppm.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(pool_scale),
                nn.Conv2d(in_channels[-1], 512, 1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            ))
        # 特征融合卷积
        self.fpn_in = nn.ModuleList()
        for in_channel in in_channels[:-1]:
            self.fpn_in.append(nn.Sequential(
                nn.Conv2d(in_channel, 512, 1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            ))
        self.fpn_out = nn.ModuleList()
        for _ in range(len(in_channels)-1):
            self.fpn_out.append(nn.Sequential(
                nn.Conv2d(512, 512, 3, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            ))
        # 分类头
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512 * (len(pool_scales) + 1), 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        self.classifier = nn.Conv2d(512, num_classes, 3, padding=1)

    def forward(self, features):
        c1, c2, c3, c4 = features
        # PPM处理
        ppm_out = [c4]
        for pool in self.ppm:
            ppm_out.append(F.interpolate(pool(c4), size=c4.shape[2:], mode='bilinear', align_corners=False))
        ppm_out = torch.cat(ppm_out, dim=1)
        p4 = self.bottleneck(ppm_out)

        # FPN上采样融合
        p3 = self.fpn_in[2](c3) + F.interpolate(p4, size=c3.shape[2:], mode='bilinear', align_corners=False)
        p3 = self.fpn_out[2](p3)
        p2 = self.fpn_in[1](c2) + F.interpolate(p3, size=c2.shape[2:], mode='bilinear', align_corners=False)
        p2 = self.fpn_out[1](p2)
        p1 = self.fpn_in[0](c1) + F.interpolate(p2, size=c1.shape[2:], mode='bilinear', align_corners=False)
        p1 = self.fpn_out[0](p1)

        # 最终分类
        out = F.interpolate(self.classifier(p1), scale_factor=4, mode='bilinear', align_corners=False)
        return out