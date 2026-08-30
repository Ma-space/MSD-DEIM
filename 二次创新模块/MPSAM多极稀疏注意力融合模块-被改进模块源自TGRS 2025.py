import torch
import torch.nn as nn
from einops import rearrange
class SeparableConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.SiLU(),
            # nn.Dropout(0.1)
        )
class IndentityBlock(nn.Module):
    def __init__(self, in_channel, kernel_size, filters, rate=1):
        super(IndentityBlock, self).__init__()
        F1, F2, F3 = filters
        self.stage = nn.Sequential(
            nn.Conv2d(in_channel, F1, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F1),
            nn.ReLU(True),
            SeparableConvBNReLU(F1, F2, kernel_size, dilation=rate),
            nn.Conv2d(F2, F3, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F3),
        )
        self.relu_1 = nn.ReLU(True)

    def forward(self, X):
        X_shortcut = X
        X = self.stage(X)
        X = X + X_shortcut
        X = self.relu_1(X)
        return X
class TKSA_SelfAttention(nn.Module):
        def __init__(self, dim, num_heads=8, bias=False):
            super(TKSA_SelfAttention, self).__init__()
            self.num_heads = num_heads

            self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

            self.qkv = nn.Conv2d(2*dim, (dim // 2) * 3, kernel_size=1, bias=bias)
            self.qkv_dwconv = nn.Conv2d((dim // 2) * 3, (dim // 2) * 3, kernel_size=3, stride=1, padding=1, groups=(dim // 2) * 3, bias=bias)
            self.project_out = nn.Conv2d(dim // 2, dim // 2 , kernel_size=1, bias=bias)
            self.attn_drop = nn.Dropout(0.)

            self.attn1 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
            self.attn2 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
            self.attn3 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
            self.attn4 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)

        def forward(self, x,y):
            b, c, h, w = x.shape

            qkv = self.qkv_dwconv(self.qkv(torch.cat([x,y],dim=1)))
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

            index = torch.topk(attn, k=int(C / 2), dim=-1, largest=True)[1]
            mask1.scatter_(-1, index, 1.)
            attn1 = torch.where(mask1 > 0, attn, torch.full_like(attn, float('-inf')))

            index = torch.topk(attn, k=int(C * 2 / 3), dim=-1, largest=True)[1]
            mask2.scatter_(-1, index, 1.)
            attn2 = torch.where(mask2 > 0, attn, torch.full_like(attn, float('-inf')))

            index = torch.topk(attn, k=int(C * 3 / 4), dim=-1, largest=True)[1]
            mask3.scatter_(-1, index, 1.)
            attn3 = torch.where(mask3 > 0, attn, torch.full_like(attn, float('-inf')))

            index = torch.topk(attn, k=int(C * 4 / 5), dim=-1, largest=True)[1]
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
            return out

class MPSAM(nn.Module):
    def __init__(self, dim_in,dim_out):
        super(MPSAM, self).__init__()
        self.branch1 = nn.Sequential(
            SeparableConvBNReLU(dim_in[0], dim_out, kernel_size=3, stride=2),
            SeparableConvBNReLU(dim_out, dim_out, kernel_size=3, stride=2),
            SeparableConvBNReLU(dim_out, dim_out, kernel_size=3, stride=2)
        )
        self.branch2 = nn.Sequential(
            SeparableConvBNReLU(dim_in[1], dim_out, kernel_size=3, stride=2),
            SeparableConvBNReLU(dim_out, dim_out, kernel_size=3, stride=2)
        )
        self.branch3 = nn.Sequential(
            SeparableConvBNReLU(dim_in[2], dim_out, kernel_size=3, stride=2)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in[3], dim_out, kernel_size=1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU6()
        )
        self.merge = nn.Sequential(
            nn.Conv2d(4 * dim_out, dim_out, kernel_size=1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU6()
        )
        self.resblock = nn.Sequential(
            IndentityBlock(in_channel=dim_out, kernel_size=3, filters=[dim_out, dim_out, dim_out]),
            IndentityBlock(in_channel=dim_out, kernel_size=3, filters=[dim_out, dim_out, dim_out])
        )
        self.transformer = TKSA_SelfAttention(dim_out)
        self.conv = nn.Conv2d(dim_out // 2 *10, dim_out, 1)
        self.dim_out=dim_out

    def forward(self, x, skip_list):
        b, c, h, w = x.shape
        list1 = []
        list2 = []

        x1 = self.branch1(skip_list[0])
        x2 = self.branch2(skip_list[1])
        x3 = self.branch3(skip_list[2])
        x = self.branch4(x)

        # CNN
        merge = self.merge(torch.cat([x, x1, x2, x3], dim=1))
        merge = self.resblock(merge)

        # Transformer
        list1.append(x)
        list1.append(x3)
        list1.append(x2)
        list1.append(x1)

        for i in range(len(list1)):
            for j in range(len(list1)):
                if i <= j:
                    att = self.transformer(list1[i], list1[j])
                    list2.append(att)

        out = self.conv(torch.concat(list2, dim=1))

        return out + merge

'''
MPSAM 有效融合多尺度特征并通过稀疏注意力建模跨层关系，实现了高效、结构感知强的特征对齐与增强。

新颖的多极稀疏注意力融合模块（MPSAM），旨在解决多尺度语义融合不充分、特征对齐不准确的问题。
该模块首先通过多极路径结构，将来自不同深度的特征统一下采样处理为相同尺度，增强其可融合性；
随后借助轻量 CNN 模块提取结构信息，并使用改进的稀疏 Transformer 对多极之间的特征进行两两交叉注意力建模，
引入多尺度 top-k 掩码以引导注意力聚焦关键区域，提升跨层级语义对齐与上下文理解能力。
最终输出通过通道融合得到全局语义丰富且结构清晰的高表达力特征。
该模块兼具局部建模能力与远程依赖建模能力，为复杂图像任务提供了更具判别性和泛化性的特征支撑。

MPSAM（Multi-Polar Sparse Attention Module）的核心作用描述是：
1.融合不同语义层级的多尺度特征，通过统一降采样与卷积融合结构提取关键语义信息。
2.利用稀疏注意力机制建模跨尺度间的重要关系，在多个“极”（multi-polar）之间进行结构对齐和上下文增强；
3.实现CNN局部建模与Transformer全局感知的协同融合，提升特征的判别性和结构完整性，特别适用于高精度的图像分割、边界检测与特征对齐等CV任务。

'''
if __name__ == "__main__":
    # 设置输入的 batch size 和空间尺寸
    B, H, W = 1, 16, 16  # 空间尺寸要和 MSAM 中下采样后的分支相匹配
    # 模拟4个分支输入，按 MPSAM 模块需要的维度创建
    skip_1 = torch.randn(B, 64, H*8, W*8)     # 分支1输入
    skip_2 = torch.randn(B, 128, H*4, W*4)    # 分支2输入
    skip_3 = torch.randn(B, 256, H*2, W*2)    # 分支3输入
    x = torch.randn(B, 512, H, W)             # 主输入 (传入branch4)

    # 构造 skip list
    skip_list = [skip_1, skip_2,skip_3]

    # 初始化 MPSAM 模块
    MPSAM = MPSAM(dim_in=[64,128,256,512],dim_out=512)
    # 前向传播
    output = MPSAM(x,skip_list)
    # 打印输出形状
    print("MPSAM 输入张量形状:", x.shape)
    print("MPSAM 输出张量形状:", output.shape)

