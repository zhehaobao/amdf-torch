import torch
import torch.nn as nn

class AMDF(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.in_channels = in_channels

        # 1️⃣ 多尺度空洞卷积（分组=1，无 bias）
        self.branch1 = nn.Conv2d(in_channels, in_channels, 3, padding=1, dilation=1, bias=False)
        self.branch2 = nn.Conv2d(in_channels, in_channels, 3, padding=2, dilation=2, bias=False)
        self.branch3 = nn.Conv2d(in_channels, in_channels, 3, padding=3, dilation=3, bias=False)
        self.branch4 = nn.Conv2d(in_channels, in_channels, 3, padding=5, dilation=5, bias=False)

        # 2️⃣ 分支级 SE 权重（4 个数）
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, 4, 1, bias=False),
            nn.Softmax(dim=1)
        )

        # 3️⃣ 融合 + BN + 残差
        self.fusion = nn.Conv2d(in_channels * 4, in_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self._init_weights()

    # 4️⃣ 权重初始化（防止 Dead ReLU 和梯度爆炸）
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        fused = torch.cat([b1, b2, b3, b4], dim=1)                      # [B, 4C, H, W]

        gap   = self.gap(x)                                            # [B, C, 1, 1]
        w     = self.fc(gap)                                           # [B, 4, 1, 1]
        w     = torch.repeat_interleave(w, self.in_channels, dim=1)    # [B, 4C, 1, 1]
        fused = fused * w
        out   = self.fusion(fused)
        out   = self.bn(out)
        return self.relu(out + x)                                      # 残差