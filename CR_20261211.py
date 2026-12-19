import torch
import torch.nn as nn
import torch.nn.functional as F


class KernelConv(nn.Module):
    def __init__(self, kernel_size=[5], sep_conv=False, core_bias=False):
        super(KernelConv, self).__init__()
        self.kernel_size = sorted(kernel_size)
        self.sep_conv = sep_conv
        self.core_bias = core_bias

    def forward(self, frames, core, white_level=1.0, rate=1):
        if len(frames.size()) == 5:
            batch_size, N, color, height, width = frames.size()
        else:
            batch_size, N, height, width = frames.size()
            color = 1
            frames = frames.view(batch_size, N, color, height, width)

        K = self.kernel_size[0]
        padding_num = (K // 2) * rate

        core = core.view(batch_size, N, -1, color, height, width)
        core_K = core[:, :, 0:K*K, ...]
        bias = None if not self.core_bias else core[:, :, -1, ...]

        if core_K.shape[2] == 1:
            core_K = core_K.expand(-1, -1, K*K, -1, -1, -1)
        

        frames_flat = frames.view(batch_size * N, color, height, width)

        if padding_num > 0:
            pad_mode = (
                'reflect'
                if height > padding_num and width > padding_num
                else 'replicate'
            )
            frames_flat = F.pad(
                frames_flat,
                (padding_num, padding_num, padding_num, padding_num),
                mode=pad_mode
            )

        patches = F.unfold(
            frames_flat,
            kernel_size=K,
            dilation=rate,
            padding=0
        )

        patches = patches.view(
            batch_size, N, color, K*K, height * width
        )
        patches = patches.permute(0, 1, 3, 2, 4).contiguous()

        core_K = core_K.reshape(
            batch_size, N, K*K, color, height * width
        )

        patches = torch.clamp(patches, -5.0, 5.0)
        core_K = torch.clamp(core_K, -5.0, 5.0)

        prod = core_K * patches
        prod = torch.clamp(prod, -20.0, 20.0)
        pred = prod.sum(dim=2)
        pred = torch.clamp(pred, -50.0, 50.0)

        pred_img_i = pred.view(
            batch_size, N, color, height, width
        )

        if color == 1:
            pred_img_i = pred_img_i.squeeze(2)

        pred_img_i = pred_img_i.mean(dim=1, keepdim=True)

        pred_img_i = F.pad(
            pred_img_i,
            (1, 1, 1, 1),
            mode='replicate'
        )
        pred_img_i = F.avg_pool2d(
            pred_img_i,
            kernel_size=3,
            stride=1,
            padding=0
        )

        pred_img_i = pred_img_i.expand(-1, N, -1, -1)

        if self.core_bias and bias is not None:
            pred_img_i = pred_img_i + bias

        pred_img_i = pred_img_i / white_level
        return pred_img_i


class Basic1(nn.Module):
    def __init__(self, spectral_num, dim):
        super(Basic1, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=spectral_num,
                out_channels=dim//4,
                kernel_size=5,
                stride=1,
                padding=5//2
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=dim//4,
                out_channels=dim,
                kernel_size=3,
                stride=1,
                padding=1
            ),
        )

    def forward(self, data):
        fm = self.conv1(data)
        return fm


class Converse2D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        scale=1,
        padding=0,
        padding_mode='reflect',
        eps=1e-3
    ):
        super(Converse2D, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps

        assert self.out_channels == self.in_channels
        assert self.kernel_size % 2 == 1

        self.weight = nn.Parameter(
            torch.randn(
                1,
                self.in_channels,
                self.kernel_size,
                self.kernel_size
            )
        )

        self.bias = nn.Parameter(
            torch.ones(1, self.in_channels, 1, 1) * 4.0
        )

        with torch.no_grad():
            self.weight.copy_(
                F.softmax(
                    self.weight.view(
                        1, self.in_channels, -1
                    ),
                    dim=-1
                ).view_as(self.weight)
            )

    @staticmethod
    def _safe_pad(x, pad, mode='reflect'):
        if pad <= 0:
            return x

        if mode == 'reflect' and (
            x.shape[-2] <= pad or x.shape[-1] <= pad
        ):
            mode = 'replicate'

        return F.pad(
            x,
            (pad, pad, pad, pad),
            mode=mode
        )

    def forward(self, x):
        original_h, original_w = x.shape[-2:]

        if self.padding > 0:
            x = self._safe_pad(
                x,
                self.padding,
                self.padding_mode
            )

        self.biaseps = torch.sigmoid(self.bias) + self.eps

        if self.scale != 1:
            x = F.interpolate(
                x,
                scale_factor=self.scale,
                mode='bilinear',
                align_corners=False
            )

        x_fft = torch.fft.rfft2(
            x,
            dim=(-2, -1)
        )

        # Numerically stable soft-thresholding in the frequency domain.
        # Scaling the original complex spectrum preserves its phase without
        # explicitly differentiating through torch.angle() at zero magnitude.
        x_mag = torch.abs(x_fft)

        threshold = (
            torch.mean(
                x_mag,
                dim=(-2, -1),
                keepdim=True
            ) * 0.5 + self.eps
        )

        x_mag_denoised = F.relu(x_mag - threshold)
        scale = x_mag_denoised / x_mag.clamp_min(self.eps)
        x_fft_denoised = x_fft * scale

        x_out = torch.fft.irfft2(
            x_fft_denoised,
            s=(x.shape[-2], x.shape[-1])
        )

        weight_reshaped = self.weight.reshape(
            self.in_channels,
            1,
            self.kernel_size,
            self.kernel_size
        )

        conv_pad = self.kernel_size // 2

        x_out = self._safe_pad(
            x_out,
            conv_pad,
            'reflect'
        )

        out = F.conv2d(
            x_out,
            weight_reshaped,
            padding=0,
            groups=self.in_channels
        )

        out = out * self.biaseps

        if self.padding > 0:
            crop = (
                self.padding * self.scale
                if self.scale != 1
                else self.padding
            )

            if crop > 0:
                out = out[
                    ...,
                    crop:-crop,
                    crop:-crop
                ]

        out = torch.clamp(out, -10.0, 10.0)

        expected_h = (
            original_h * self.scale
            if self.scale != 1
            else original_h
        )

        expected_w = (
            original_w * self.scale
            if self.scale != 1
            else original_w
        )

        if out.shape[-2:] != (expected_h, expected_w):
            out = F.interpolate(
                out,
                size=(expected_h, expected_w),
                mode='bilinear',
                align_corners=False
            )

        return out

    def p2o(self, psf, shape):
        otf = torch.zeros(
            psf.shape[:-2] + shape
        ).type_as(psf)

        otf[..., :psf.shape[-2], :psf.shape[-1]].copy_(psf)

        otf = torch.roll(
            otf,
            (
                -int(psf.shape[-2] / 2),
                -int(psf.shape[-1] / 2)
            ),
            dims=(-2, -1)
        )

        otf = torch.fft.fftn(
            otf,
            dim=(-2, -1)
        )

        return otf


class LayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape,
        eps=1e-6,
        data_format="channels_first"
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.ones(normalized_shape)
        )

        self.bias = nn.Parameter(
            torch.zeros(normalized_shape)
        )

        self.eps = eps
        self.data_format = data_format

        if self.data_format not in [
            "channels_last",
            "channels_first"
        ]:
            raise NotImplementedError

        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps
            )

        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)

            x = (x - u) / torch.sqrt(s + self.eps)

            x = (
                self.weight[:, None, None] * x
                + self.bias[:, None, None]
            )

            return x


class GuidedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.lowpass = nn.Sequential(
            nn.Conv2d(
                dim, dim, 3,
                padding=1,
                groups=dim,
                bias=False
            ),
            nn.Conv2d(
                dim, dim, 1,
                bias=False
            )
        )

        self.injection_head = nn.Sequential(
            nn.Conv2d(
                dim * 2, dim,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.GELU(),
            nn.Conv2d(
                dim, dim,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, F_s, F_o, return_maps=False):

        F_s_low = self.lowpass(F_s)
        F_s_high = F_s - F_s_low

        g = self.injection_head(
            torch.cat([F_o, F_s_high], dim=1)
        )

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

        self.middle = nn.Conv2d(
            dim * 2,
            dim,
            1,
            bias=False
        )

        self.dwconv = Converse2D(
            dim,
            dim,
            3,
            2,
            3
        )

        self.kernel_pred = KernelConv(
            kernel_size=[5]
        )

        self.rate = nn.Conv2d(
            dim,
            dim,
            1,
            bias=False
        )

        self.grad_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(self, x, n=256):
        x1 = self.shallow1(x)

        x2 = self.shallow2(
            F.avg_pool2d(
                x1,
                kernel_size=2,
                stride=2
            )
        )

        x2_up = self.dwconv(x2)

        if (
            x2_up.shape[-2] != x1.shape[-2]
            or x2_up.shape[-1] != x1.shape[-1]
        ):
            x2_up = F.interpolate(
                x2_up,
                size=(x1.shape[-2], x1.shape[-1]),
                mode='bilinear',
                align_corners=False
            )

        x3 = self.middle(
            torch.cat([x1, x2_up], dim=1)
        )

        pred1 = self.kernel_pred(
            x1, x3, 1, rate=1
        )

        pred3 = self.kernel_pred(
            x1, x3, 1, rate=3
        )

        pred_cat = pred1 + pred3
        pred_cat = self.rate(pred_cat)

        grad_x = torch.abs(
            pred_cat[:, :, :, 1:]
            - pred_cat[:, :, :, :-1]
        )

        grad_y = torch.abs(
            pred_cat[:, :, 1:, :]
            - pred_cat[:, :, :-1, :]
        )

        grad_x = F.pad(
            grad_x,
            [0, 1, 0, 0]
        )

        grad_y = F.pad(
            grad_y,
            [0, 0, 0, 1]
        )

        gradient_magnitude = (
            (grad_x + grad_y).mean(dim=1, keepdim=True) / 2
        )

        # Keep the learned scale positive and bounded away from zero.
        safe_grad_scale = self.grad_scale.abs().clamp_min(1e-3)
        mask = torch.sigmoid(
            -gradient_magnitude / safe_grad_scale
        )

        x = pred_cat * (1 - mask)

        return x, mask


class CR_module_1208(nn.Module):
    def __init__(
        self,
        dim,
        spectral_num,
        init_weights=False
    ):
        super().__init__()

        self.init_weights = init_weights

        self.cloudy_detect = CloudDetection(
            spectral_num,
            dim
        )

        self.sto = STO_module(dim, dim)

        self.fusion = GuidedFusion(dim)

        self.mb = AttBlock(
            dim,
            2,
            5,
            3
        )

        self.guidedfusion = GuidedFusion(dim)

        self.band_expand_1 = nn.Conv2d(
            dim,
            spectral_num,
            3,
            1,
            1,
            bias=False
        )

        if self.init_weights == True:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_out',
                    nonlinearity='relu'
                )

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x0, x1, return_mask=False):
        x0_1, cloud_mask = self.cloudy_detect(x0)

        x1 = self.sto(x1)

        x = self.fusion(x0_1, x1)

        x0_mb = self.mb(x)

        x = self.guidedfusion(x, x0_mb)

        out = self.band_expand_1(x)

        if return_mask:
            return out, x0_1, cloud_mask

        return out


class STO_module(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()

        self.dim = dim

        self.shallow = nn.Conv2d(
            2,
            dim,
            3,
            1,
            1,
            bias=False
        )

        self.mb = SimpleSAFM_STO(
            dim,
            out_dim
        )

    def forward(self, x):
        if x.shape[1] != self.dim:
            x = self.shallow(x)

        x = self.mb(x)

        return x


class SimpleSAFM_STO(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()

        self.proj = nn.Conv2d(
            dim,
            dim,
            3,
            1,
            1,
            bias=False
        )

        self.dwconv = Converse2D(
            dim//2,
            dim//2,
            3,
            4,
            3
        )

        self.frequency = Basic1(
            dim//2,
            dim//2
        )

        self.kernel_pred = KernelConv(
            kernel_size=[5]
        )

        self.rate = nn.Conv2d(
            dim//2,
            dim//2,
            1,
            bias=False
        )

        self.out = nn.Conv2d(
            dim,
            out_dim,
            1,
            1,
            0,
            bias=False
        )

        self.act = nn.GELU()

    def forward(self, x):
        h, w = x.size()[-2:]

        x0, x1 = self.proj(x).chunk(
            2,
            dim=1
        )

        x0 = self.frequency(x0)

        x2 = F.adaptive_avg_pool2d(
            x0,
            (h//4, w//4)
        )

        x2 = self.dwconv(x2)

        if (
            x2.shape[-2] != x0.shape[-2]
            or x2.shape[-1] != x0.shape[-1]
        ):
            x2 = F.interpolate(
                x2,
                size=(x0.shape[-2], x0.shape[-1]),
                mode='bilinear',
                align_corners=False
            )

        pred1 = self.kernel_pred(
            x0, x2, 1, rate=1
        )

        pred3 = self.kernel_pred(
            x0, x2, 1, rate=3
        )

        x2 = pred1 + pred3

        x2 = self.rate(x2)

        x2 = self.act(x2) * x0

        x = torch.cat([x1, x2], dim=1)

        x = self.out(
            self.act(x)
        )

        return x


class SimpleSAFM(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.proj = nn.Conv2d(
            dim,
            dim,
            3,
            1,
            1,
            bias=False
        )

        self.dwconv = Converse2D(
            dim//2,
            dim//2,
            3,
            4,
            3
        )

        self.frequency = LKA(
            dim//2,
            dim//2,
            3
        )

        self.out = nn.Conv2d(
            dim,
            dim,
            1,
            1,
            0,
            bias=False
        )

        self.act = nn.GELU()

    def forward(self, x):
        h, w = x.size()[-2:]

        x0, x1 = self.proj(x).chunk(
            2,
            dim=1
        )

        x0 = self.frequency(x0)

        x2 = F.adaptive_avg_pool2d(
            x0,
            (h//4, w//4)
        )

        x2 = self.dwconv(x2)

        if (
            x2.shape[-2] != x0.shape[-2]
            or x2.shape[-1] != x0.shape[-1]
        ):
            x2 = F.interpolate(
                x2,
                size=(x0.shape[-2], x0.shape[-1]),
                mode='bilinear',
                align_corners=False
            )

        x2 = self.act(x2) * x0

        x = torch.cat([x1, x2], dim=1)

        x = self.out(
            self.act(x)
        )

        return x


class LKA(nn.Module):
    def __init__(self, indim, dim, size0):
        super().__init__()

        self.conv0 = nn.Conv2d(
            indim,
            dim,
            size0,
            padding=size0//2
        )

        self.conv_amp_3 = nn.Conv2d(
            indim,
            indim,
            3,
            1,
            1,
            bias=False
        )

        self.conv_amp_1 = nn.Conv2d(
            indim,
            indim,
            1
        )

        self.conv_pha_3 = nn.Conv2d(
            indim,
            indim,
            3,
            1,
            1,
            bias=False
        )

        self.conv_pha_1 = nn.Conv2d(
            indim,
            indim,
            1
        )

        self.eps = 1e-3

    def forward(self, x):
        x_mean = x.mean(
            dim=[2, 3],
            keepdim=True
        )

        # Population standard deviation avoids NaN for singleton spatial axes.
        x_std = x.std(
            dim=[2, 3],
            keepdim=True,
            unbiased=False
        ).clamp_min(self.eps)

        x_norm = (x - x_mean) / x_std

        x_norm = torch.clamp(
            x_norm,
            -5.0,
            5.0
        )

        x_ttf = torch.fft.rfft2(
            x_norm,
            dim=(2, 3)
        )

        # Stable magnitude and phase. torch.angle() has an undefined
        # derivative at a zero complex coefficient; replace near-zero
        # coefficients before atan2 so the phase branch has finite gradients.
        real = x_ttf.real
        imag = x_ttf.imag
        raw_amp = torch.abs(x_ttf)
        valid_phase = raw_amp > self.eps
        safe_real = torch.where(valid_phase, real, torch.ones_like(real))
        safe_imag = torch.where(valid_phase, imag, torch.zeros_like(imag))
        amp = raw_amp.clamp_min(self.eps)
        pha = torch.atan2(safe_imag, safe_real)

        amp = torch.clamp(
            amp,
            max=50.0
        )

        pha = torch.tanh(
            pha / 10.0
        ) * 10.0

        amp_fea_3 = self.conv_amp_3(amp)
        amp_fea_1 = self.conv_amp_1(amp)

        pha_fea_3 = self.conv_pha_3(pha)
        pha_fea_1 = self.conv_pha_1(pha)

        amp_fea_3 = torch.clamp(
            amp_fea_3,
            -20.0,
            20.0
        )

        amp_fea_1 = torch.clamp(
            amp_fea_1,
            -20.0,
            20.0
        )

        pha_fea_3 = torch.tanh(
            pha_fea_3 / 10.0
        ) * 10.0

        pha_fea_1 = torch.tanh(
            pha_fea_1 / 10.0
        ) * 10.0

        real_13 = (
            amp_fea_1 * torch.cos(pha_fea_3)
            + self.eps
        )

        imag_31 = (
            amp_fea_3 * torch.sin(pha_fea_1)
            + self.eps
        )

        real_31 = (
            amp_fea_3 * torch.cos(pha_fea_1)
            + self.eps
        )

        imag_13 = (
            amp_fea_1 * torch.sin(pha_fea_3)
            + self.eps
        )

        s_1, s_2 = x.shape[2], x.shape[3]

        out = torch.complex(
            real_13 + real_31,
            imag_31 + imag_13
        )

        x_recon = torch.fft.irfft2(
            out,
            s=(s_1, s_2)
        )

        x_recon = torch.abs(
            x_recon + self.eps
        )

        x_recon = x_recon * x_std + x_mean

        x = self.conv0(x_recon)

        return x


class AttBlock(nn.Module):
    def __init__(
        self,
        dim,
        ffn_scale,
        expand_kernel=3,
        compress_kernel=1
    ):
        super().__init__()

        self.conv1 = SimpleSAFM(dim)

        expand_padding = expand_kernel // 2
        compress_padding = compress_kernel // 2

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                dim,
                int(dim * ffn_scale),
                expand_kernel,
                1,
                expand_padding,
                bias=False
            ),
            nn.GELU(),
            nn.Conv2d(
                int(dim * ffn_scale),
                dim,
                compress_kernel,
                1,
                compress_padding,
                bias=False
            )
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        return out


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CR_module_1208(dim=32, spectral_num=4).to(device).eval()
    dummy_x0 = torch.rand(1, 4, 256, 256, device=device)
    dummy_x1 = torch.rand(1, 2, 256, 256, device=device)
    with torch.no_grad():
        y = model(dummy_x0, dummy_x1)
    print("Smoke test output:", tuple(y.shape),
          "finite:", bool(torch.isfinite(y).all()))
