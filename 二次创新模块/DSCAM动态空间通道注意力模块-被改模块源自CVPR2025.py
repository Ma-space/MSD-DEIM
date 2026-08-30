import torch.nn.functional as F
#代码地址：https://github.com/saadwazir/MCADS-Decoder/blob/main/mcadsDecoder.py
import torch
import torch.nn as nn
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None):
        super(ConvBlock, self).__init__()
        if out_channels is None:
            out_channels = in_channels

        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1,
            groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.act(x)

        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.act(x)

        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # GAP
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # GMP

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.SiLU(),  # Swish activation
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        scale = avg_out + max_out
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        # Input will have 4 channels: mean, max, min, sum
        self.conv = nn.Sequential(
            nn.Conv2d(4, 1, kernel_size=7, padding=3, groups=1),
            nn.SiLU(),
            nn.Conv2d(1, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        mean_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        min_out, _ = torch.min(x, dim=1, keepdim=True)
        sum_out = torch.sum(x, dim=1, keepdim=True)

        pool = torch.cat([mean_out, max_out, min_out, sum_out], dim=1)
        attention = self.conv(pool)
        return x * attention


class CASAB(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(CASAB, self).__init__()
        self.convblock = ConvBlock(in_channels,in_channels)
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.convblock(x)
        ca = self.channel_attention(x)
        sa = self.spatial_attention(x)
        return ca + sa


class DynamicSpatialAttention(nn.Module):
    def __init__(self, in_channels=32, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.kernel_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # [B, C, 1, 1]
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, kernel_size ** 2, kernel_size=1)  # [B, k*k, 1, 1]
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 每个样本生成一个动态卷积核 [B, k*k, 1, 1] → [B, 1, k, k]
        kernels = self.kernel_generator(x).view(B, 1, self.kernel_size, self.kernel_size)
        # 2. 对每个样本取通道平均 [B, 1, H, W]
        x_mean = x.mean(dim=1, keepdim=True)
        # 3. reshape 成 grouped convolution 所需格式
        x_mean = x_mean.view(1, B, H, W)  # → [1, B, H, W]
        kernels = kernels.view(B, 1, self.kernel_size, self.kernel_size)  # [B, 1, k, k]
        # 4. 执行 grouped convolution，每个 kernel 只作用于对应的样本
        att = F.conv2d(
            x_mean,
            weight=kernels,
            padding=self.kernel_size // 2,
            groups=B
        )
        # 5. reshape 回原格式 + sigmoid
        att = att.view(B, 1, H, W)
        att = self.sigmoid(att)
        # 6. 应用注意力图
        return x * att
class DSCAM(nn.Module):
    def __init__(self, in_channels,  kernel_size=3): # 这个 kernel_size可以动态去设置
        super(DSCAM, self).__init__()
        self.convblock = ConvBlock(in_channels,in_channels)
        self.channel_attention = ChannelAttention(in_channels, reduction=16)
        self.DynamicSpatialAttention = DynamicSpatialAttention(in_channels, kernel_size=kernel_size)
        self.rule = nn.ReLU()
    def forward(self, x):
        x = self.convblock(x)
        ca = self.channel_attention(x)
        sa = self.DynamicSpatialAttention(ca)
        att = self.rule(sa+x)
        return att * x

'''
DSCAM模块通过引入动态空间注意力机制（DynamicSpatialAttention）来自TGRS 2025论文，它对每个样本都根据输入图像的特征生成一个动态的卷积核，
并通过分组卷积的方式来进行自适应空间特征建模。动态生成卷积核使得模型能够根据图像内容动态调整空间注意力的计算，
进而捕捉到更多的空间信息和长距离依赖。这对于复杂背景或图像中细节丰富的医学图像分割任务尤为重要。
同时使用 ReLU 激活函数来增强非线性转换，使得融合后的特征更加复杂和丰富。
ReLU 激活有助于将负值特征抑制为零，增强模型的表达能力和训练时的稳定性。
'''
if __name__ == '__main__':
    input = torch.rand(1, 64, 32, 32)
    DSCAM= DSCAM(in_channels=64,kernel_size=7)
    output = DSCAM(input)
    print('DSCAM input_size:', input.size())
    print('DSCAM output_size:', output.size())

