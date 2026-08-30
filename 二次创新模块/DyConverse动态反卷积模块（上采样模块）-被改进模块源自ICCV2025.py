import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')
# class Converse2D(nn.Module): #原论文模块
#     def __init__(self, in_channels, out_channels, kernel_size=5, scale=2, padding=4, padding_mode='circular', eps=1e-5):
#         super(Converse2D, self).__init__()
#         """
#         Converse2D Operator for Image Restoration Tasks.
#
#         Args:
#             x (Tensor): Input tensor of shape (N, in_channels, H, W), where
#                         N is the batch size, H and W are spatial dimensions.
#             in_channels (int): Number of channels in the input tensor.
#             out_channels (int): Number of channels produced by the operation.
#             scale (int): Upsampling factor. For example, `scale=2` doubles the resolution.
#             padding (int): Padding size. Recommended value is `kernel_size - 1`.
#             padding_mode (str, optional): Padding method. One of {'reflect', 'replicate', 'circular', 'constant'}.
#                                         Default is `circular`.
#             eps (float, optional): Small value added to denominators for numerical stability.
#                                 Default is a small value like 1e-5.
#
#             Tensor: Output tensor of shape (N, out_channels, H * scale, W * scale), where spatial dimensions
#                     are upsampled by the given scale factor.
#         """
#
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.kernel_size = kernel_size
#         self.scale = scale
#         self.padding = padding
#         self.padding_mode = padding_mode
#         self.eps = eps
#
#         # ensure depthwise
#         assert self.out_channels == self.in_channels
#         self.weight = nn.Parameter(torch.randn(1, self.in_channels, self.kernel_size, self.kernel_size))
#         self.weight.data = nn.functional.softmax(self.weight.data.view(1, self.in_channels, -1), dim=-1).view(1,
#                                                                                                               self.in_channels,
#                                                                                                               self.kernel_size,
#                                                                                                               self.kernel_size)
#     def forward(self, x):
#
#         if self.padding > 0:
#             x = nn.functional.pad(x, pad=[self.padding, self.padding, self.padding, self.padding],
#                                   mode=self.padding_mode, value=0)
#
#         self.biaseps = torch.sigmoid(self.bias - 9.0) + self.eps
#         _, _, h, w = x.shape
#
#         STy_AiFengheguai = self.upsample(x, scale=self.scale)
#
#         if self.scale != 1:
#             x = nn.functional.interpolate(x, scale_factor=self.scale, mode='nearest')
#
#         FB = self.p2o(self.weight, (h * self.scale, w * self.scale))
#         FBC = torch.conj(FB)
#         F2B = torch.pow(torch.abs(FB), 2)
#         FBFy = FBC * torch.fft.fftn(STy_AiFengheguai, dim=(-2, -1))
#
#         FR = FBFy + torch.fft.fftn(self.biaseps * x, dim=(-2, -1))
#         FBR = torch.mean(self.splits(x1, self.scale), dim=-1, keepdim=False)
#         invW = torch.mean(self.splits(F2B, self.scale), dim=-1, keepdim=False)
#         invWBR_AiFengheguai = FBR.div(invW + self.biaseps)
#         FCBinvWBR = FBC * invWBR_AiFengheguai.repeat(1, 1, self.scale, self.scale)
#         FX = (FR - FCBinvWBR) / self.biaseps
#         out = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))
#
#         if self.padding > 0:
#             out = out[..., self.padding * self.scale:-self.padding * self.scale,
#                   self.padding * self.scale:-self.padding * self.scale]
#
#         return out
#
#     def splits(self, a, scale):
#         '''
#         Split tensor `a` into `scale x scale` distinct blocks.
#         Args:
#             a: Tensor of shape (..., W, H)
#             scale: Split factor
#         Returns:
#             b: Tensor of shape (..., W/scale, H/scale, scale^2)
#         '''
#         *leading_dims, W, H = a.size()
#         W_s, H_s = W // scale, H // scale
#
#         # Reshape to separate the scale factors
#         b = a.view(*leading_dims, scale, W_s, scale, H_s)
#
#         # Generate the permutation order
#         permute_order = list(range(len(leading_dims))) + [len(leading_dims) + 1, len(leading_dims) + 3,
#                                                           len(leading_dims), len(leading_dims) + 2]
#         b = b.permute(*permute_order).contiguous()
#
#         # Combine the scale dimensions
#         b = b.view(*leading_dims, W_s, H_s, scale * scale)
#         return b
#
#     def p2o(self, psf, shape):
#         otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
#         otf[..., :psf.shape[-2], :psf.shape[-1]].copy_(psf)
#         otf = torch.roll(otf, (-int(psf.shape[-2] / 2), -int(psf.shape[-1] / 2)), dims=(-2, -1))
#         otf = torch.fft.fftn(otf, dim=(-2, -1))
#
#         return otf
#
#     def upsample(self, x, scale=3):
#         st = 0
#         z = torch.zeros((x.shape[0], x.shape[1], x.shape[2] * scale, x.shape[3] * scale)).type_as(x)
#         z[..., st::scale, st::scale].copy_(x)
#         return z

def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)
def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)

class DySample(nn.Module):
    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False):
        super(DySample, self).__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ['lp', 'pl']
        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % scale ** 2 == 0
        assert in_channels >= groups and in_channels % groups == 0

        if style == 'pl':
            in_channels = in_channels // scale ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        normal_init(self.offset, std=0.001)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1)
            constant_init(self.scope, val=0.)

        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h])).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h])).transpose(1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.view(B, -1, H, W), self.scale).view(
            B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode='bilinear',
                             align_corners=False, padding_mode="border").view(B, -1, self.scale * H, self.scale * W)

    def forward_lp(self, x):
        if hasattr(self, 'scope'):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x):
        if self.style == 'pl':
            return self.forward_pl(x)
        return self.forward_lp(x)


class DyConverse(nn.Module):
    def __init__(self, in_channels, scale=2,style='lp',kernel_size=5,  padding=4, padding_mode='circular', eps=1e-5):
        super(DyConverse, self).__init__()

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.kernel_size = kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps

        assert self.out_channels == self.in_channels

        self.weight = nn.Parameter(torch.randn(1, self.in_channels, self.kernel_size, self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(1, self.in_channels, 1, 1))
        self.weight.data = nn.functional.softmax(self.weight.data.view(1, self.in_channels, -1), dim=-1).view(
            1, self.in_channels, self.kernel_size, self.kernel_size
        )
        # 引入动态上采样模块，它的style包含两种风格不同的风格：style='lp' / ‘pl’
        self.dy_upsample = DySample(in_channels, scale=scale, style=style, groups=4, dyscope=True)

    def forward(self, x):
        if self.padding > 0:
            x = nn.functional.pad(x, pad=[self.padding] * 4, mode=self.padding_mode, value=0)

        self.biaseps = torch.sigmoid(self.bias - 9.0) + self.eps
        _, _, h, w = x.shape

        # 使用动态上采样
        STy = self.dy_upsample(x) #使用动态上采样去改进，替代原本的最近邻/零填充式上采样

        if self.scale != 1:
            x = nn.functional.interpolate(x, scale_factor=self.scale, mode='nearest')

        FB = self.p2o(self.weight, (h * self.scale, w * self.scale))
        FBC = torch.conj(FB)
        F2B = torch.pow(torch.abs(FB), 2)
        FBFy = FBC * torch.fft.fftn(STy, dim=(-2, -1))

        FR = FBFy + torch.fft.fftn(self.biaseps * x, dim=(-2, -1))
        x1 = FB.mul(FR)
        FBR = torch.mean(self.splits(x1, self.scale), dim=-1, keepdim=False)
        invW = torch.mean(self.splits(F2B, self.scale), dim=-1, keepdim=False)
        invWBR = FBR.div(invW + self.biaseps)
        FCBinvWBR = FBC * invWBR.repeat(1, 1, self.scale, self.scale)
        FX = (FR - FCBinvWBR) / self.biaseps
        out = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))

        if self.padding > 0:
            out = out[..., self.padding * self.scale:-self.padding * self.scale,
                      self.padding * self.scale:-self.padding * self.scale]

        return out

    def splits(self, a, scale):
        *leading_dims, W, H = a.size()
        W_s, H_s = W // scale, H // scale
        b = a.view(*leading_dims, scale, W_s, scale, H_s)
        permute_order = list(range(len(leading_dims))) + [len(leading_dims)+1, len(leading_dims)+3,
                                                           len(leading_dims), len(leading_dims)+2]
        b = b.permute(*permute_order).contiguous()
        b = b.view(*leading_dims, W_s, H_s, scale * scale)
        return b

    def p2o(self, psf, shape):
        otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
        otf[..., :psf.shape[-2], :psf.shape[-1]].copy_(psf)
        otf = torch.roll(otf, (-int(psf.shape[-2] / 2), -int(psf.shape[-1] / 2)), dims=(-2, -1))
        otf = torch.fft.fftn(otf, dim=(-2, -1))
        return otf


# 第一点：相较于最近邻或零填充等固定模式，DySample 利用可学习的 offset 对原始特征进行空间重映射。
# 第二点：实现对结构敏感的局部重建，显著提升上采样过程中的信息重用与图像细节恢复能力。
# 第三点：改进核心目的是通过DySample替代原本的最近邻/零填充式上采样，提升动态上采样质量和感知能力。

'''
   style='lp' / ‘pl’ 两种不同风格的区别
   
   # 'lp' (局部感知):
   这种风格直接在输入特征图的每个局部区域生成偏移量，然后基于这些偏移进行上采样。
   这意味着每个输出像素的位置都是由其对应输入区域内的内容直接影响的，
   适用于需要精细控制每个输出位置如何从输入特征中取样的情况。
   在需要保持局部特征连续性和细节信息的任务（如图像超分辨率、细节增强）中，'lp' 风格可能会表现得更好。

   # 'pl' (像素shuffle后局部感知):
   在应用偏移量之前，首先通过像素shuffle操作打乱输入特征图的像素排列，
   这实质上是一种空间重排，能够促进通道间的信息交互。随后，再进行与'lp'类似的局部感知上采样。
   这种风格可能更有利于全局上下文的融合和特征的重新组织，适合于那些需要较强依赖于相邻区域上下文信息的任务
   （例如语义分割，全景分割）。像素shuffle增加了特征图的表征能力，有助于模型捕捉更广泛的上下文信息。

   # 两者各有优势，依赖于特定任务的需求：
   如果任务强调保留和增强局部细节，那么 'lp' 可能是更好的选择。
   如果任务需要更多的全局上下文信息和特征重组，'pl' 可能更合适。
'''

if __name__ == "__main__":
    # 这个scale参数，控制我们上采样特征图放大原始图像的几倍; style包含两种风格不同的风格：style='lp' / ‘pl’
    model = DyConverse(in_channels=32, scale=2 ,style='lp')
    input_tensor = torch.randn(1, 32, 64, 64)
    output = model(input_tensor)
    print("DyConverse Input shape :", input_tensor.shape)
    print("DyConverse Output shape:", output.shape)

