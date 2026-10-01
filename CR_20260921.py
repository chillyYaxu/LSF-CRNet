import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import ops
from torchsummary import summary
from thop import profile
from thop import clever_format


class KernelConv(nn.Module):
    """
    the class of computing prediction
    """
    def __init__(self, kernel_size=[5], sep_conv=False, core_bias=False):
        super(KernelConv, self).__init__()
        self.kernel_size = sorted(kernel_size)
        self.sep_conv = sep_conv
        self.core_bias = core_bias

    def _sep_conv_core(self, core, batch_size, N, color, height, width):
        """
        convert the sep_conv core to conv2d core
        2p --> p^2
        :param core: shape: batch*(N*2*K)*height*width
        :return:
        """
        kernel_total = sum(self.kernel_size)
        core = core.view(batch_size, N, -1, color, height, width)
        if not self.core_bias:
            core_1, core_2 = torch.split(core, kernel_total, dim=2)
        else:
            core_1, core_2, core_3 = torch.split(core, kernel_total, dim=2)
        # output core
        core_out = {}
        cur = 0
        for K in self.kernel_size:
            t1 = core_1[:, :, cur:cur + K, ...].view(batch_size, N, K, 1, 3, height, width)
            t2 = core_2[:, :, cur:cur + K, ...].view(batch_size, N, 1, K, 3, height, width)
            core_out[K] = torch.einsum('ijklno,ijlmno->ijkmno', [t1, t2]).view(batch_size, N, K * K, color, height, width)
            cur += K
        # it is a dict
        return core_out, None if not self.core_bias else core_3.squeeze()

    def _convert_dict(self, core, batch_size, N, color, height, width):
        """
        make sure the core to be a dict, generally, only one kind of kernel size is suitable for the func.
        :param core: shape: batch_size*(N*K*K)*height*width
        :return: core_out, a dict
        """
        core_out = {}
        core = core.view(batch_size, N, -1, color, height, width)
        core_out[self.kernel_size[0]] = core[:, :, 0:self.kernel_size[0]**2, ...]
        bias = None if not self.core_bias else core[:, :, -1, ...]
        return core_out, bias

    def forward(self, frames, core, white_level=1.0, rate=1):
        """
        compute the pred image according to core and frames
        :param frames: [batch_size, N, 3, height, width]
        :param core: [batch_size, N, dict(kernel), 3, height, width]
        :return:
        """
        if len(frames.size()) == 5:
            batch_size, N, color, height, width = frames.size()
        else:
            batch_size, N, height, width = frames.size()
            color = 1
            frames = frames.view(batch_size, N, color, height, width)
        if self.sep_conv:
            core, bias = self._sep_conv_core(core, batch_size, N, color, height, width)
        else:
            core, bias = self._convert_dict(core, batch_size, N, color, height, width)
        img_stack = []
        pred_img = []
        kernel = self.kernel_size[::-1]
        for index, K in enumerate(kernel):
            if not img_stack:
                padding_num = (K//2) * rate
                frame_pad = F.pad(frames, [padding_num, padding_num, padding_num, padding_num])
                for i in range(0, K):
                    for j in range(0, K):
                        img_stack.append(frame_pad[..., i*rate:i*rate + height, j*rate:j*rate + width])
                img_stack = torch.stack(img_stack, dim=2)
            else:
                k_diff = (kernel[index - 1] - kernel[index]) // 2
                img_stack = img_stack[:, :, k_diff:-k_diff, ...]
            # print('img_stack:', img_stack.size())
            pred_img.append(torch.sum(
                core[K].mul(img_stack), dim=2, keepdim=False
            ))
        pred_img = torch.stack(pred_img, dim=0)
        # print('pred_stack:', pred_img.size())
        pred_img_i = torch.mean(pred_img, dim=0, keepdim=False)
        #print("pred_img_i", pred_img_i.size())
        # N = 1
        pred_img_i = pred_img_i.squeeze(2)
        #print("pred_img_i", pred_img_i.size())
        # if bias is permitted
        if self.core_bias:
            if bias is None:
                raise ValueError('The bias should not be None.')
            pred_img_i += bias
        # print('white_level', white_level.size())
        pred_img_i = pred_img_i / white_level
        #pred_img = torch.mean(pred_img_i, dim=1, keepdim=True)
        # print('pred_img:', pred_img.size())
        # print('pred_img_i:', pred_img_i.size())
        return pred_img_i

class Basic1(nn.Module):
    def __init__(self, spectral_num, dim):
        super(Basic1, self).__init__()

        self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels=spectral_num, out_channels=dim//4, kernel_size=5, stride=1, padding=5//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels=dim//4, out_channels=dim, kernel_size=3, stride=1, padding=1),
            )
        
        
    def forward(self, data):
        fm = self.conv1(data)
        return fm

"""
# --------------------------------------------
# implementation of Converse2d operator ^_^
# --------------------------------------------
"""
class Converse2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale=1, padding=0, padding_mode='circular', eps=1e-5):
        super(Converse2D, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps

        # 确保深度可分离（输入输出通道一致）
        assert self.out_channels == self.in_channels
        self.weight = nn.Parameter(torch.randn(1, self.in_channels, self.kernel_size, self.kernel_size))
        
        # 原代码的偏置初始化
        self.bias = nn.Parameter(torch.ones(1, self.in_channels, 1, 1) * 4.0)
        
        # 原代码的权重初始化
        self.weight.data = nn.functional.softmax(
            self.weight.data.view(1, self.in_channels, -1), dim=-1
        ).view(1, self.in_channels, self.kernel_size, self.kernel_size)
        
    def forward(self, x):
        # 1. 空间填充
        if self.padding > 0:
            x = nn.functional.pad(x, pad=[self.padding, self.padding, self.padding, self.padding], 
                                  mode=self.padding_mode, value=0)

        # 2. 偏置项计算（核心思想部分）
        self.biaseps = torch.sigmoid(self.bias) + self.eps
        
        _, _, h, w = x.shape
        target_h, target_w = h * self.scale, w * self.scale

        # 3. 【唯一修改之处】使用标准双线性插值替代原代码中强制隔点补零的 upsample
        # 如果 scale==1，则没有任何影响，直接等于 x
        if self.scale != 1:
            x_up = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)
        else:
            x_up = x

        # 4. 核心反卷积公式计算（全部保留）
        # 原代码用 STy 表示上采样后的 x，这里直接用 x_up 代替，逻辑完全一致
        STy = x_up
        
        # 构造频域的 OTF（光学传递函数）
        FB = self.p2o(self.weight, (target_h, target_w))
        FBC = torch.conj(FB)
        F2B = torch.pow(torch.abs(FB), 2)
        
        # 公式完全保留
        FBFy = FBC * torch.fft.fftn(STy, dim=(-2, -1))
        
        # 注意：原代码此处公式中，第二项用的 x（原图）尺寸必须与 FBFy 一样
        # 因为 x 我们已经放大为 x_up 了，所以此处用 x_up 完美对齐尺寸
        FR = FBFy + torch.fft.fftn(self.biaseps * x_up, dim=(-2, -1))
        
        x1 = FB.mul(FR)
        FBR = torch.mean(self.splits(x1, self.scale), dim=-1, keepdim=False)
        invW = torch.mean(self.splits(F2B, self.scale), dim=-1, keepdim=False)
        
        invWBR = FBR.div(invW + self.biaseps)
        FCBinvWBR = FBC * invWBR.repeat(1, 1, self.scale, self.scale)
        FX = (FR - FCBinvWBR) / self.biaseps
        
        # 转回空间域（核心思想部分）
        out = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))

        # 5. 裁剪掉 padding 边缘
        if self.padding > 0:
            out = out[..., self.padding*self.scale:-self.padding*self.scale, 
                      self.padding*self.scale:-self.padding*self.scale]

        return out

    def splits(self, a, scale):
        # 原代码的 splits 函数，不动
        *leading_dims, W, H = a.size()
        W_s, H_s = W // scale, H // scale
        b = a.view(*leading_dims, scale, W_s, scale, H_s)
        permute_order = list(range(len(leading_dims))) + [len(leading_dims) + 1, len(leading_dims) + 3, 
                                                          len(leading_dims), len(leading_dims) + 2]
        b = b.permute(*permute_order).contiguous()
        b = b.view(*leading_dims, W_s, H_s, scale * scale)
        return b

    def p2o(self, psf, shape):
        # 原代码的 p2o 函数，不动
        otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
        otf[..., :psf.shape[-2], :psf.shape[-1]].copy_(psf)
        otf = torch.roll(otf, (-int(psf.shape[-2]/2), -int(psf.shape[-1]/2)), dims=(-2, -1))
        otf = torch.fft.fftn(otf, dim=(-2, -1))
        return otf



# Layer Norm
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

#modified by SKFusion
class GuidedFusion(nn.Module):
    """
    Deep Pan-sharpening Inspired Injection (DPII) — 标准 3x3 卷积版.

    设计动机:
      经典 GS pan-sharpening 通过注入 PAN 高频细节来增强 MS 影像。
      本模块用深度学习实现, 同时保持每一步的物理可解释性。

    可解释的三步机制:
      Step 1 (Learnable low-pass decomposition):
          F_s_low = Conv3x3(F_s)        ← 标准 3x3 卷积作为可学习低通
          F_s_high = F_s - F_s_low       ← SAR 结构高频细节
      Step 2 (Spatially-adaptive injection coefficient):
          g = σ(MLP([F_s, F_o, F_s_high])) ∈ [0,1]
      Step 3 (Interpretable GS injection):
          F_out = F_o + g ⊙ F_s_high

    改动说明:
      - lowpass 从 depthwise 3x3 改为标准 3x3 卷积 (表达力更强)
      - injection_head 的空间聚合从 depthwise 改为标准 3x3
      - 参数量从 ~4C² 增至 ~12C², 但表达力显著提升

    可解释性:
      - F_s_low / F_s_high / g 都有明确物理含义
      - 可直接可视化, 验证 g 是否对齐云区
    """

    def __init__(self, dim, num_groups=8):
        super().__init__()
        self.dim = dim

        while dim % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.num_groups = num_groups

        # ---- Step 1: 可学习低通分解 (标准 3x3 卷积) ----
        self.lowpass = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, bias=False
        )

        # ---- Step 2: 空间自适应注入系数 (标准 3x3 卷积) ----
        self.injection_head = nn.Sequential(
            # 通道融合
            nn.Conv2d(dim * 3, dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, dim),
            nn.GELU(),
            # 空间聚合 (标准 3x3, 表达力更强)
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, dim),
            nn.GELU(),
            # 输出注入系数
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, F_s, F_o, return_maps=False):
        """
        Args:
            F_s: (B, C, H, W)  SAR 结构特征
            F_o: (B, C, H, W)  云滤除光学特征
            return_maps: bool  是否返回中间图
        Returns:
            F_out: (B, C, H, W)  融合后特征
            (可选) dict: {F_s_low, F_s_high, g}
        """
        # ---- Step 1: 可学习低通分解 ----
        F_s_low = self.lowpass(F_s)              # 低频背景
        F_s_high = F_s - F_s_low                  # 高频细节

        # ---- Step 2: 空间自适应注入系数 ----
        g = self.injection_head(
            torch.cat([F_s, F_o, F_s_high], dim=1)
        )                                          # (B, C, H, W), [0,1]

        # ---- Step 3: GS 注入 ----
        F_out = F_o + g * F_s_high

        if return_maps:
            return F_out, {
                'F_s_low': F_s_low,
                'F_s_high': F_s_high,
                'g': g
            }
        return F_out
    

class CloudDetection(nn.Module):
    def __init__(self, spectral_num, dim):
        super(CloudDetection, self).__init__()
        self.shallow1 = Basic1(spectral_num, dim)
        self.shallow2 = Basic1(dim, dim)
        self.middle = nn.Conv2d(dim*2, dim, 1, bias=False)
        self.dwconv = Converse2D(dim, dim, 3, 2, 3)

        self.kernel_pred = KernelConv(kernel_size=[5])
        self.rate = nn.Conv2d(dim*4, dim, 1, bias=False)
        
        # 创新点：梯度引导的云检测（云区域梯度小）
        self.grad_scale = nn.Parameter(torch.tensor(0.1))
 
    def forward(self, x, n=256):
        x1 = self.shallow1(x)
        x2 = self.shallow2(F.avg_pool2d(x1, kernel_size=2, stride=2))
        x3 = self.middle(torch.cat([x1, self.dwconv(x2)], dim=1))

        pred1 = self.kernel_pred(x1, x3, 1, rate=1)
        pred2 = self.kernel_pred(x1, x3, 1, rate=2)
        pred3 = self.kernel_pred(x1, x3, 1, rate=3)
        pred4 = self.kernel_pred(x1, x3, 1, rate=4)

        pred_cat = self.rate(torch.cat([pred1, pred2, pred3, pred4], dim=1))
        
        # 核心创新：云区域梯度小，晴空区域梯度大
        # 计算局部梯度
        grad_x = torch.abs(pred_cat[:, :, :, 1:] - pred_cat[:, :, :, :-1])
        grad_y = torch.abs(pred_cat[:, :, 1:, :] - pred_cat[:, :, :-1, :])
        
        # 填充到原尺寸
        grad_x = F.pad(grad_x, [0, 1, 0, 0])
        grad_y = F.pad(grad_y, [0, 0, 0, 1])
        
        # 梯度均值作为纹理复杂度指标
        gradient_magnitude = (grad_x + grad_y).mean(dim=1, keepdim=True) / 2
        
        # 小梯度=云，大梯度=地物
        # 使用可学习参数调整敏感度
        mask = torch.sigmoid(-gradient_magnitude / self.grad_scale.abs())
        
        # 软加权去除云
        x = pred_cat * (1 - mask)
        return x


#Cloud removal
class CR_module_0921(nn.Module):
    def __init__(self, dim, spectral_num, init_weights=False):
        super().__init__()  
        self.init_weights = init_weights
        self.cloudy_detect = CloudDetection(spectral_num, dim)        
        self.sto = STO_module(dim, dim)
        self.fusion = GuidedFusion(dim)
        self.mb = AttBlock(dim, 2, 5, 3)
        self.guidedfusion = GuidedFusion(dim)       
        self.band_expand_1 = nn.Conv2d(dim, spectral_num, 3, 1, 1, bias=False)    
        
        if self.init_weights == True:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', 
                                         nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x0, x1):
        
        x0_1 = self.cloudy_detect(x0)
        x1 = self.sto(x1)
        x = self.fusion(x0_1, x1)

        x0_mb = self.mb(x)
        x = self.guidedfusion(x, x0_mb)
        x = self.band_expand_1(x) 
        return x

# SAR to Optical block
class STO_module(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()  
        self.dim = dim  # 添加这行，保存dim为实例变量
        self.shallow = nn.Conv2d(2, dim, 3, 1, 1, bias=False)
        self.mb = SimpleSAFM_STO(dim, out_dim)

    def forward(self, x):
        # 检查输入通道数是否需要转换
        if x.shape[1] != self.dim:  # x.shape[1]是输入通道数
            x = self.shallow(x)
        x = self.mb(x)
        return x

class SimpleSAFM_STO(nn.Module):
    def __init__(self, dim,out_dim):
        super().__init__()  
        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, bias=False)
        self.dwconv =  Converse2D(dim//2, dim//2, 3,8,3)
        self.frequency = Basic1(dim//2,dim//2)
        self.kernel_pred = KernelConv(kernel_size=[5])
        self.rate= nn.Conv2d(dim*2, dim//2, 1, bias=False)
        self.out = nn.Conv2d(dim, out_dim, 1, 1, 0, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        h, w = x.size()[-2:]

        x0, x1 = self.proj(x).chunk(2, dim=1)
        x0 = self.frequency(x0)

        x2 = F.adaptive_max_pool2d(x0, (h//8, w//8))
        x2 = self.dwconv(x2)

        pred1 = self.kernel_pred(x0, x2, 1, rate=1)
        pred2 = self.kernel_pred(x0, x2, 1, rate=2)
        pred3 = self.kernel_pred(x0, x2, 1, rate=3)
        pred4 = self.kernel_pred(x0, x2, 1, rate=4)
        x2 = self.rate(torch.cat([torch.cat([torch.cat([pred1, pred2], dim=1), pred3], dim=1), pred4], dim=1))
        x2 = self.act(x2) * x0

        x = torch.cat([x1, x2], dim=1)
        x = self.out(self.act(x))
        return x

#modified by simple SAFM
class SimpleSAFM(nn.Module):
    def __init__(self, dim):
        super().__init__()  
        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, bias=False)
        self.dwconv =  Converse2D(dim//2, dim//2, 3,8,3)
        self.frequency = LKA(dim//2,dim//2,3)
        self.out = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        h, w = x.size()[-2:]

        x0, x1 = self.proj(x).chunk(2, dim=1)
        x0 = self.frequency(x0)

        x2 = F.adaptive_max_pool2d(x0, (h//8, w//8))
        x2 = self.dwconv(x2)
        #x2 = F.interpolate(x2, size=(h, w), mode='bilinear')
        x2 = self.act(x2) * x0

        x = torch.cat([x1, x2], dim=1)
        x = self.out(self.act(x))
        return x


class LKA(nn.Module):
    def __init__(self, indim, dim, size0):
        super().__init__()
        self.conv0 = nn.Conv2d(indim, dim, size0, padding=size0//2)
        self.conv_amp_3 = DeformConv2d(indim, indim) 
        self.conv_amp_1 = nn.Conv2d(indim, indim, 1)
        self.conv_pha_3 = DeformConv2d(indim, indim)
        self.conv_pha_1 = nn.Conv2d(indim, indim, 1)
        self.eps = 1e-6
      
    def forward(self, x):
        # 1. 输入归一化
        x_mean = x.mean(dim=[2, 3], keepdim=True)
        x_std = x.std(dim=[2, 3], keepdim=True) + self.eps
        x_norm = (x - x_mean) / x_std
        
        # 2. FFT
        x_ttf = torch.fft.rfft2(x_norm, dim=(2, 3))
        
        # 3. 限制数值范围
        amp = torch.abs(x_ttf) + self.eps
        pha = torch.angle(x_ttf)
        
        pha = torch.tanh(pha / 10.0) * 10.0  # 软截断到[-10, 10]，梯度平滑
        
        # 5. 特征提取
        amp_fea_3 = self.conv_amp_3(amp)
        amp_fea_1 = self.conv_amp_1(amp)
        pha_fea_3 = self.conv_pha_3(pha)
        pha_fea_1 = self.conv_pha_1(pha)
        
        pha_fea_3 = torch.tanh(pha_fea_3 / 10.0) * 10.0
        pha_fea_1 = torch.tanh(pha_fea_1 / 10.0) * 10.0
        
        # 6. 更稳定的计算
        real_13 = amp_fea_1 * torch.cos(pha_fea_3) + self.eps
        imag_31 = amp_fea_3 * torch.sin(pha_fea_1) + self.eps
        
        real_31 = amp_fea_3 * torch.cos(pha_fea_1) + self.eps
        imag_13 = amp_fea_1 * torch.sin(pha_fea_3) + self.eps
        
        # 7. 复数重建
        s_1, s_2 = x.shape[2], x.shape[3]
        out = torch.complex(real_13 + real_31, imag_31 + imag_13)
        
        # 8. 反变换
        x_recon = torch.fft.irfft2(out, s=(s_1, s_2))
        
        # 9. 幅度处理和反归一化
        x_recon = torch.abs(x_recon + self.eps)
        x_recon = x_recon * x_std + x_mean
        
        x = self.conv0(x_recon)
        
        return x

class DeformConv2d(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.p_conv = nn.Conv2d(inc, 2*kernel_size*kernel_size, kernel_size=3, padding=1, stride=stride)

 
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, padding = padding, stride=kernel_size, bias=bias)

    def forward(self, x):
        offset = self.p_conv(x) # (batch, 2N, h/stride, w/stride)
        # (b, 2N, h, w) 获取公式中的坐标p
        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2

        if self.padding:
            x = self.zero_padding(x)
        # (b, 2N, h, w)
        p = self._get_p(offset, dtype)

        # (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2)-1), torch.clamp(q_lt[..., N:], 0, x.size(3)-1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2)-1), torch.clamp(q_rb[..., N:], 0, x.size(3)-1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        # clip p
        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2)-1), torch.clamp(p[..., N:], 0, x.size(3)-1)], dim=-1)

        # bilinear kernel (b, h, w, N)
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        # (b, c, h, w, N)
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # (b, c, h, w, N)
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt

        ''' 整形，方便卷积计算  → (batch_size, in_channel, kernel*h, kernel*w)'''
        x_offset = self._reshape_x_offset(x_offset, ks)
        

        out = self.conv(x_offset)
        return out

    def _get_p_n(self, N, dtype):
        p_n_x, p_n_y = torch.meshgrid(torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1),torch.arange(-(self.kernel_size-1)//2, (self.kernel_size-1)//2+1))
        # (2N, 1)
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        p_n = p_n.view(1, 2*N, 1, 1).type(dtype)

        return p_n

    def _get_p_0(self, h, w, N, dtype):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h*self.stride+1, self.stride),
            torch.arange(1, w*self.stride+1, self.stride))
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)

        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1)//2, offset.size(2), offset.size(3)

        # (1, 2N, 1, 1)
        p_n = self._get_p_n(N, dtype)
        # (1, 2N, h, w)
        p_0 = self._get_p_0(h, w, N, dtype)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        # (b, c, h*w)
        x = x.contiguous().view(b, c, -1)

        # (b, h, w, N)
        index = q[..., :N]*padded_w + q[..., N:]  # offset_x*w + offset_y
        # (b, c, h*w*N)
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)

        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)

        return x_offset

    def _reshape_x_offset(self,x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s+ks].contiguous().view(b, c, h, w*ks) for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h*ks, w*ks)

        return x_offset




class AttBlock(nn.Module):
    def __init__(self, dim, ffn_scale,expand_kernel=3, compress_kernel=1):
        super().__init__()

        self.conv1 = SimpleSAFM(dim)

        expand_padding = expand_kernel // 2
        compress_padding = compress_kernel // 2
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(dim, int(dim*ffn_scale), expand_kernel, 1, expand_padding, bias=False),
            nn.GELU(),
            nn.Conv2d(int(dim*ffn_scale), dim, compress_kernel, 1, compress_padding, bias=False)
        )


    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        return out
    
        


if __name__== '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # PyTorch v0.4.0
    model = CR_module_0921(dim=32,  spectral_num=4).to(device)
    # output_pan=model(torch.randn(1,1,64,64).to(device),torch.randn(1,8,64,64).to(device))
    MACs, params = profile(model, inputs=(torch.randn(1,4,256,256).to(device),torch.randn(1,2,256,256).to(device)))

    # 将结果转换为更易于阅读的格式
    MACs, params = clever_format([MACs, params], '%.3f')

    print(f"运算量：{MACs}, 参数量：{params}")

    # summary(model,[(1,64,64), (8,64,64)])
