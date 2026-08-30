import torch
import torch.nn as nn
from torch.nn import functional as F

# 定义层归一化（LayerNorm）模块
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        # 初始化权重和偏置参数
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps  # 防止除零的常数
        self.data_format = data_format  # 数据格式（channels_last 或 channels_first）

        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError  # 如果格式不合法，抛出错误

        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        # 根据数据格式，进行层归一化
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)  # 计算均值
            s = (x - u).pow(2).mean(1, keepdim=True)  # 计算方差
            x = (x - u) / torch.sqrt(s + self.eps)  # 标准化
            x = self.weight[:, None, None] * x + self.bias[:, None, None]  # 应用权重和偏置
            return x


# 定义一个卷积模块，用于计算空间注意力
class StripConv(nn.Module):
    def __init__(self, dim, k1, k2):
        super().__init__()
        # 深度可分离卷积操作
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(k1, k2), stride=1, padding=(k1 // 2, k2 // 2), groups=dim)
        self.conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(k2, k1), stride=1, padding=(k2 // 2, k1 // 2), groups=dim)
        self.conv1 = nn.Conv2d(dim, dim, 1)  # 1x1卷积

    def forward(self, x):
        # 通过一系列卷积操作计算空间注意力
        attn = self.conv0(x)
        attn = self.conv_spatial1(attn)
        attn = self.conv_spatial2(attn)
        attn = self.conv1(attn)  # 最终的注意力映射
        return x * attn  # 将原始输入与注意力映射进行逐元素相乘


# 定义一个包含多个卷积模块的模块
class StripModule(nn.Module):
    def __init__(self, d_model, k1=1, k2=19):
        super().__init__()

        # 定义投影层，激活函数以及空间注意力模块
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()  # 使用 GELU 激活函数
        self.spatial_gating_unit = StripConv(d_model, k1, k2)  # 空间门控单元
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)  # 另一个投影层

    def forward(self, x):
        # 保存输入用于后续的快捷连接
        shortcut = x.clone()

        # 先通过卷积和激活函数
        x = self.proj_1(x)
        x = self.activation(x)

        # 通过空间门控单元进行处理
        x = self.spatial_gating_unit(x)

        # 经过第二个投影层
        x = self.proj_2(x)

        # 将输入和输出通过快捷连接加起来
        x = x + shortcut
        return x


# 定义多尺度大核注意力模块（MLKSA）
'''
MLKSA模块结合了多尺度大核卷积、条带卷积、深度可分离卷积和空间注意力机制，旨在提高图像处理任务中的精度和计算效率。
1.通过使用长条形卷积核，条带卷积能够在水平方向或垂直方向上捕捉更长的特征，减少冗余信息。
2.条带卷积专注于图像的主要方向性特征。
3.多尺度卷积进一步增强了图像的局部和全局特征提取能力。
4.空间注意力机制则帮助模型聚焦关键区域，提升细节恢复能力。
MLKSA模块在CV任务中有效地提高了特征提取、增强特征表示，
并通过深度可分离卷积减少计算量，提升了计算效率。
'''
class MLKSA(nn.Module):
    def __init__(self, n_feats, K_list=[9, 15, 19]):#K_list 这个条带大核列表，可以自己灵活设置，可以多跑跑消融实验，丰富工作量。
        super().__init__()

        i_feats = 2 * n_feats  # 输入特征的两倍大小

        self.n_feats = n_feats
        self.i_feats = i_feats

        # 定义归一化层
        self.norm = LayerNorm(n_feats, data_format='channels_first')

        # 可学习的缩放参数
        self.scale = nn.Parameter(torch.zeros((1, n_feats, 1, 1)), requires_grad=True)

        # 定义不同尺度的大核注意力层
        self.LKSA3 = nn.Sequential(
            StripModule(n_feats // 3, 1, K_list[2]),
            nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
        self.LKSA2 = nn.Sequential(
            StripModule(n_feats // 3, 1, K_list[1]),
            nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
        self.LKSA1 = nn.Sequential(
            StripModule(n_feats // 3, 1, K_list[0]),
            nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
        # 定义多个卷积操作来提取不同尺度的特征
        self.X3 = nn.Conv2d(n_feats // 3, n_feats // 3, 3, 1, 1, groups=n_feats // 3)
        self.X5 = nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 5 // 2, groups=n_feats // 3)
        self.X7 = nn.Conv2d(n_feats // 3, n_feats // 3, 7, 1, 7 // 2, groups=n_feats // 3)
        # 输入和输出的投影层
        self.proj_first = nn.Sequential(
            nn.Conv2d(n_feats, i_feats, 1, 1, 0))
        self.proj_last = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 1, 1, 0))
    def forward(self, x, pre_attn=None, RAA=None):
        # 保存输入用于后续的快捷连接
        shortcut = x.clone()
        # 先进行归一化
        x = self.norm(x)
        # 通过投影层扩展特征
        x = self.proj_first(x)
        # 将输入张量分成两部分
        a, x = torch.chunk(x, 2, dim=1)
        # 将注意力部分分成三块，分别处理
        a_1, a_2, a_3 = torch.chunk(a, 3, dim=1)
        # 计算多尺度注意力
        a = torch.cat([self.LKSA1(a_1) * self.X3(a_1),
                       self.LKSA2(a_2) * self.X5(a_2),
                       self.LKSA3(a_3) * self.X7(a_3)],
                      dim=1)
        # 将注意力加到输入特征上，并通过投影层生成最终输出
        x = self.proj_last(x * a) * self.scale + shortcut
        return x

# 输入 N C H W,  输出 N C H W
if __name__ == '__main__':
    ch = 10  # 输入通道数
    # 实例化模型对象
    model = MLKSA(ch * 3)
    # 生成随机输入张量，大小为 (1, 30, 32, 32)
    input = torch.randn(1, ch * 3, 32, 32)
    # 将输入传入模型进行前向传播
    output = model(input)
    # 打印输入和输出的形状
    print('MLKSA_input_size:', input.size())
    print('MLKSA_output_size:', output.size())

