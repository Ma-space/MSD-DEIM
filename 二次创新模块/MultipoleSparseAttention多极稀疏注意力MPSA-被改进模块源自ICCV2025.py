import math
import torch
import torch.nn as nn
from typing import Literal
from einops import rearrange
from einops.layers.torch import Rearrange
class TKSA(nn.Module):
    def __init__(self, dim, num_heads=8, bias=False):
        super(TKSA, self).__init__()
        self.num_heads = num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(0.)

        self.attn1 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn2 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn3 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn4 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)

    def forward(self, x):
        x = x.permute(0,3,1,2)
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        _, _, C, _ = q.shape

        mask1 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask2 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask3 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask4 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)

        attn = (q @ k.transpose(-2, -1)) * self.temperature

        index = torch.topk(attn, k=int(C/2), dim=-1, largest=True)[1]
        mask1.scatter_(-1, index, 1.)
        attn1 = torch.where(mask1 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*2/3), dim=-1, largest=True)[1]
        mask2.scatter_(-1, index, 1.)
        attn2 = torch.where(mask2 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*3/4), dim=-1, largest=True)[1]
        mask3.scatter_(-1, index, 1.)
        attn3 = torch.where(mask3 > 0, attn, torch.full_like(attn, float('-inf')))

        index = torch.topk(attn, k=int(C*4/5), dim=-1, largest=True)[1]
        mask4.scatter_(-1, index, 1.)
        attn4 = torch.where(mask4 > 0, attn, torch.full_like(attn, float('-inf')))

        attn1 = attn1.softmax(dim=-1)
        attn2 = attn2.softmax(dim=-1)
        attn3 = attn3.softmax(dim=-1)
        attn4 = attn4.softmax(dim=-1)

        out1 = (attn1 @ v)
        out2 = (attn2 @ v)
        out3 = (attn3 @ v)
        out4 = (attn4 @ v)

        out = out1 * self.attn1 + out2 * self.attn2 + out3 * self.attn3 + out4 * self.attn4

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out.permute(0,2,3,1)

class FeedForward(nn.Module):
    """
    MLP block with pre-layernorm, GELU activation, and dropout.
    """

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class MPSA(nn.Module):  #B C H W Multipole Attention 多极注意力
    """
    Hierarchical local attention across multiple scales with down/up-sampling.
    """

    def __init__(
        self,
        in_channels,
        image_size,
        local_attention_kernel_size=2,
        local_attention_stride=2,
        downsampling="conv",
        upsampling= "conv",
        sampling_rate=2,
        heads=4,
        dim_head=16,
        dropout=0.1,
        channel_scale=1,
    ):
        super().__init__()

        # self.levels = int(math.log(image_size, sampling_rate))  # math.log(x, base)
        self.levels = 5
        channels_conv = [in_channels * (channel_scale**i) for i in range(self.levels)]

        # A shared local attention layer for all levels
        # self.Attention = LocalAttention2D(
        #     kernel_size=local_attention_kernel_size,
        #     stride=local_attention_stride,
        #     dim=channels_conv[0],
        #     heads=heads,
        #     dim_head=dim_head,
        #     dropout=dropout,
        # )
        self.TopKAttention = TKSA(in_channels) #

        if downsampling == "avg_pool":
            self.down = nn.Sequential(
                Rearrange("B H W C -> B C H W"),
                nn.AvgPool2d(kernel_size=sampling_rate, stride=sampling_rate),
                Rearrange("B C H W -> B H W C"),
            )

        elif downsampling == "conv":
            self.down = nn.Sequential(
                Rearrange("B H W C -> B C H W"),
                nn.Conv2d(
                    in_channels=channels_conv[0],
                    out_channels=channels_conv[0],
                    kernel_size=sampling_rate,
                    stride=sampling_rate,
                    bias=False,
                ),
                Rearrange("B C H W -> B H W C"),
            )

        if upsampling == "avg_pool":
            current = image_size

            for _ in range(self.levels):
                assert (
                    current % sampling_rate == 0
                ), f"Image size not divisible by sampling_rate size at level {_}: current={current}, sampling_ratel={sampling_rate}"
                current = current // sampling_rate

            self.up = nn.Sequential(
                Rearrange("B H W C -> B C H W"),
                nn.Upsample(scale_factor=sampling_rate, mode="nearest"),
                Rearrange("B C H W -> B H W C"),
            )

        elif upsampling == "conv":
            self.up = nn.Sequential(
                Rearrange("B H W C -> B C H W"),
                nn.ConvTranspose2d(
                    in_channels=channels_conv[0],
                    out_channels=channels_conv[0],
                    kernel_size=sampling_rate,
                    stride=sampling_rate,
                    bias=False,
                ),
                Rearrange("B C H W -> B H W C"),
            )

    def forward(self, x):
        # x: [B, H, W, C], returns the same shape
        # Level 0
        x = x.permute(0,2,3,1)
        x_in = x

        x_out = []
        # x_out.append(self.Attention(x_in))
        x_out.append(self.TopKAttention(x_in))
        # Levels from 1 to L
        for l in range(1, self.levels):
            x_in = self.down(x_in)
            x_out_down =  self.TopKAttention(x_in)
            x_out.append(x_out_down)

        res = x_out.pop()
        for l, out_down in enumerate(x_out[::-1]):
            res = out_down + (1 / (l + 1)) * self.up(res)

        return res.permute(0,3,2,1)

class MPSABlock(nn.Module): # 多极注意力块
    """
    Transformer block stacking multiple Multipole_Attention2D + FeedForward layers.
    """

    def __init__(
        self,
        in_channels,
        image_size,
        kernel_size=2,  # Local attention patch size
        local_attention_stride=2,  # stride（与 kernel_size 相同）
        downsampling="conv",  # 使用卷积做下采样
        upsampling="conv",  # 使用反卷积做上采样
        sampling_rate=2,  # 每层下采样/上采样缩放因子
        depth=2,  # 堆叠层数
        heads=4,  # 注意力头数
        dim_head=16,  # 每个头的维度
        att_dropout=0.1,  # 注意力 dropout
        channel_scale=1,  # 多尺度通道扩展倍率（设为1保持通道数一致）

    ):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.layers = nn.ModuleList([])
        mlp_dim = int(4*in_channels)  # FeedForward中间层维度
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        MPSA(
                            in_channels,
                            image_size,
                            kernel_size,
                            local_attention_stride,
                            downsampling,
                            upsampling,
                            sampling_rate,
                            heads,
                            dim_head,
                            att_dropout,
                            channel_scale,
                        ),
                        FeedForward(in_channels, mlp_dim),
                    ]
                )
            )

    def forward(self, x):
        """
        Expected input shape: [B, H, W, C]
        """
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x.permute(0,2,3,1)).permute(0,3,1,2) + x
        return self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)

# MultipoleSparseAttention多极稀疏注意力MPSA
'''
TKSA模块对传统Transformer中的自注意力机制进行了改进。
在标准的Transformer中，自注意力机制会基于查询（Query）和键（Key）的所有对应关系来聚合特征，
但这样做的一个问题是，并非所有的键都与查询相关，因此使用这些不相关的键来估计自注意力值会在特征聚合中引入潜在的噪声。

为了解决这个问题，TKSA模块引入了一个可学习的top-k选择算子，这个算子能够自适应地保留每个查询对应的键中最关键的自注意力分数。
具体来说，TKSA首先计算查询和键之间的点积注意力，然后应用top-k选择算子来选择最大的K个相似度分数，忽略其他较小的分数。
这样，注意力就从密集变为稀疏，只关注最重要的信息。  （比如关注/突出图像或是文本重要信息，这不就是注意力机制的主要作用）

通过这种稀疏注意力机制，TKSA模块能够更有效地进行特征聚合，增强图像细节信息。
实验结果表明，使用TKSA模块的模型在多个数据集上都取得了比基线方法更好的结果。

这个模块适用于：图像增强任务（比如如去雨、去噪、去模糊、暗光增强等），目标检测、图像分割、图像分类、
             图像超分辨率任务等计算机视觉CV任务
'''
if __name__ == '__main__':
    # 定义输入张量的形状为 B, C, H, W
    input = torch.randn(1, 32, 64, 64)
    # 创建 MPSA模块
    MPSA = MPSA(in_channels=32,image_size=64)  #第一个模块 ：多极注意力
    # 将输入图像传入Multipole_Attention模块进行处理
    output = MPSA(input)
    # 输出结果的形状
    # 打印输入和输出的形状
    print('MPSA_input_size:', input.size())
    print('MPSA_output_size:', output.size())

    MPSABlock = MPSABlock(in_channels=32,image_size=64)  #第二个模块 ：多极注意力块
    # 将输入图像传入MPSA模块进行处理
    output = MPSABlock (input)
    # 输出结果的形状
    # 打印输入和输出的形状
    print('MPSABlock_input_size:', input.size())
    print('MPSABlock_output_size:', output.size())

