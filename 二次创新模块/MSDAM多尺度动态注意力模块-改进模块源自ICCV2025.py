import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ConvAtt2(nn.Module):
    def __init__(self, in_channels, att_channels=16, lk_size=13, sk_size=3, reduction=2):
        """
        :param in_channels: AIFHG输入特征图通道数
        :param att_channels: AIFHG用于注意力通道数，默认为16
        :param lk_size: AIFHG 静态大核卷积核尺寸（如图中13）
        :param sk_size: AIFHG动态卷积核尺寸（如图中3）
        :param reduction: AIFHG动态卷积中间层压缩因子
        """
        super().__init__()
        self.in_channels = in_channels
        self.att_channels = att_channels
        self.idt_channels = in_channels - att_channels
        self.lk_size = lk_size
        self.sk_size = sk_size

        # 动态卷积核生成器
        self.kernel_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(att_channels, att_channels // reduction, 1),
            nn.GELU(),#AIFHG
            nn.Conv2d(att_channels // reduction, att_channels * sk_size * sk_size, 1)
        )
        nn.init.zeros_(self.kernel_gen[-1].weight)
        nn.init.zeros_(self.kernel_gen[-1].bias)

        # 共享静态大核卷积核：定义为参数，非卷积层
        self.lk_filter = nn.Parameter(torch.randn(att_channels, att_channels, lk_size, lk_size))
        nn.init.kaiming_normal_(self.lk_filter, mode='fan_out', nonlinearity='relu')

        # 融合层
        self.fusion = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.att_channels + self.idt_channels, f"Input channel {C} must match att + idt ({self.att_channels} + {self.idt_channels})"

        # 通道拆分
        F_att, F_idt = torch.split(x, [self.att_channels, self.idt_channels], dim=1)

        # 生成动态卷积核 [B * att, 1, 3, 3]
        kernel = self.kernel_gen(F_att).reshape(B * self.att_channels, 1, self.sk_size, self.sk_size)

        # 动态卷积操作
        F_att_re = rearrange(F_att, 'b c h w -> 1 (b c) h w')
        out_dk = F.conv2d(F_att_re, kernel, padding=self.sk_size // 2, groups=B * self.att_channels)
        out_dk = rearrange(out_dk, '1 (b c) h w -> b c h w', b=B, c=self.att_channels)

        # 静态大核卷积
        out_lk = F.conv2d(F_att, self.lk_filter, padding=self.lk_size // 2)

        # 融合（两个卷积结果加和）
        out_att = out_lk + out_dk

        # 拼接 F_idt（保留通道）
        out = torch.cat([out_att, F_idt], dim=1)

        # 1x1 融合
        out = self.fusion(out)
        return out
class MSDAM(nn.Module): #Multi-Scale Dynamic Attention Module
    def __init__(self, in_channels, out_channels, levels=4,lk_size=13): # levels 代表特征金字塔的层数，可以灵活修改做消融实验。lk_size 这个参数是控制ConvAtt模块的卷积核，可以自己灵活修改。
        super(MSDAM, self).__init__()
        self.levels = levels
        # 下采样（Down）层：每个尺度级别应用卷积 -> ReLU -> 卷积
        self.downsample_layers = nn.ModuleList()
        for i in range( levels):
            # 下采样：卷积 -> ReLU -> 卷积
            i = i + 1
            if i == 1:
                self.downsample_layers.append(nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, dilation=1, padding=1),  # C2D (3)
                    nn.ReLU(),
                    nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)  # C2D (1)
                ))
            else:
                self.downsample_layers.append(nn.Sequential(
                    nn.AvgPool2d(kernel_size=2**(i-1), stride=2**(i-1)),
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, dilation=2*i+1, padding=2*i+1),  # C2D (3)
                    nn.ReLU(),
                    nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)  # C2D (1)
                ))

        # 上采样（Up）层
        self.upsample_layers = nn.ModuleList()
        for i in range( levels):
            i=i+1
            if i == 1:
                self.upsample_layers.append(nn.Identity())  # Up
            else:
                self.upsample_layers.append(nn.Upsample(scale_factor=2**(i-1), mode='nearest'))  # Up

        # 最后的输出卷积层
        self.conv1x1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.final_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.sigmod = nn.Sigmoid()
        self.rule = nn.ReLU()
        self.DyAtt = ConvAtt2(in_channels,lk_size = lk_size)

    def forward(self, x):
        # 存储每一层的特征
        features = []
        for i in range(self.levels):
            downsampled = self.downsample_layers[i](x)  # 下采样
            features.append(downsampled)

        # 多尺度特征融合
        output = features[0]
        output = self.DyAtt(output)
        for i in range(1, self.levels):
            output +=  self.upsample_layers[i](self.DyAtt(features[i])) # 上采样并融合特征

        # 最后的卷积输出
        output = self.final_conv(output)

        return output
'''
多尺度动态注意力模块(Multi-Scale Dynamic Attention Module)是一种面向图像视觉任务设计的特征增强模块（我们就把它看成一种特征增强模块即可！），
旨在通过多尺度结构建模（多尺度比较好理解：类似特征金字塔，我喜欢这样举例子，因为金字塔每一层特征图尺度不一样）
与动态注意力机制融合（动态注意力指的是ConvAtt2模块，这个也是ICCV2025顶会中的模块，也挺好用的），
提升模型对空间结构与语义细节的感知能力，尤其适用于小目标识别、复杂结构理解等需要精细建模的任务 。

MSDAM主要作用总结以下三方面：
    1.提取多尺度特征以适应不同空间感受野
        a.通过并行的多尺度下采样路径，使用不同大小的卷积核与空洞卷积，获得局部与全局不同语义层次的特征；
        b.有效捕捉目标的不同尺度表现，增强模型对大结构与微小细节的感知能力。
    2.施加输入自适应的动态注意力机制
        a.利用 ConvAtt2 模块对每个尺度的特征图动态生成卷积核，实现内容自适应的卷积操作；
        b.结合静态大核卷积与动态卷积，突出关键结构区域并抑制冗余信息。
    3.特征融合与输出增强
        a.各尺度分支特征经过上采样对齐并加权融合，统一输出尺寸；
        b.通过1×1卷积融合全尺度信息，生成最终增强输出，有利于后续其它任务集成。
'''
if __name__ == '__main__':
    # 定义输入张量的形状为 B, C, H, W
    input =  torch.randn(1, 64, 256, 256)  # 输入大小为[1, 64, 256, 256]
    # 创建 MSDAM模块
    MSDAM = MSDAM(in_channels=64, out_channels=128, levels=4,lk_size=13)
    # 将输入图像传入MultiScaleAttention模块进行处理
    output = MSDAM(input)
    # 打印输入和输出的形状
    print("MSDAM Input shape :", input.shape)
    print("MSDAM Output shape:", output.shape)

