import torch.nn as nn
import torch

def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()

    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    if len(in_shape) >= 4:
        out_shape4 = out_shape

    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        if len(in_shape) >= 4:
            out_shape4 = out_shape * 8

    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)

    return scratch


class DAFH(nn.Module):
    def __init__(self, channels, factor=8, norm_type='layer', init_alpha=0.5):
        super().__init__()
        # 动态调整groups，确保每组至少有8个通道
        self.groups = min(factor, channels // 8)
        assert channels % self.groups == 0, "channels must be divisible by groups"
        self.channels_per_group = channels // self.groups

        # 空间注意力路径（3x3卷积）
        self.spatial_path = nn.Sequential(
            nn.Conv2d(self.channels_per_group, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        # 深度路径（带LayerNorm）
        self.depthwise_path = nn.Sequential(
            nn.Conv2d(self.channels_per_group, self.channels_per_group, 3,
                      padding=1, groups=self.channels_per_group),
            self._get_norm_layer(norm_type),
            nn.Conv2d(self.channels_per_group, self.channels_per_group, 1)
        )

        # 增强型通道注意力（SE风格）
        self.channel_attn1 = self._build_channel_attention()
        self.channel_attn2 = self._build_channel_attention()

        # 自适应融合参数（初始化）
        self.alpha = nn.Parameter(torch.tensor([float(init_alpha)]))

        self._init_weights()

    def _build_channel_attention(self):
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.channels_per_group, self.channels_per_group // 4, 1),
            nn.ReLU(),
            nn.Conv2d(self.channels_per_group // 4, self.channels_per_group, 1),
            nn.Sigmoid()
        )

    def _get_norm_layer(self, norm_type):
        if norm_type == 'layer':
            return nn.GroupNorm(1, self.channels_per_group)
        elif norm_type == 'instance':
            return nn.InstanceNorm2d(self.channels_per_group)
        return nn.Identity()

    def _init_weights(self):
        # 空间路径初始化
        nn.init.kaiming_normal_(self.spatial_path[0].weight, mode='fan_in', nonlinearity='leaky_relu')
        nn.init.constant_(self.spatial_path[0].bias, 0)

        # 通道注意力初始化
        for m in [self.channel_attn1, self.channel_attn2]:
            nn.init.kaiming_normal_(m[1].weight, mode='fan_in')
            nn.init.zeros_(m[1].bias)
            nn.init.xavier_normal_(m[3].weight, gain=nn.init.calculate_gain('sigmoid'))
            nn.init.zeros_(m[3].bias)

        # 深度路径初始化
        nn.init.kaiming_normal_(self.depthwise_path[0].weight, mode='fan_out')
        nn.init.kaiming_normal_(self.depthwise_path[2].weight, mode='fan_out')

    def forward(self, x):
        residual = x
        b, c, h, w = x.size()
        x = x.contiguous()
        group_x = x.view(b * self.groups, self.channels_per_group, h, w)

        # Branch I: Depthwise Path (D_i)
        dw_feature = self.depthwise_path(group_x)
        ca1 = self.channel_attn1(dw_feature) # Legato a DSConv

        # Branch II: Spatial Path (S_i)
        spatial_mask = self.spatial_path(group_x)
        modulated_x = group_x * spatial_mask
        ca2 = self.channel_attn2(modulated_x) # Legato a SA

        # Eq. 10: C_i = (alpha * CA1(D_i) + (1 - alpha) * CA2(S_i)) odot G_i
        # alpha=1 -> focus su Branch-I (DSConv, fine-grained); alpha=0 -> Branch-II (SA, semantic)
        alpha = self.alpha.clamp(0.0, 1.0)
        fused_attn = alpha * ca1 + (1 - alpha) * ca2

        enhanced = group_x * fused_attn
        return enhanced.view(b, c, h, w) + residual


class ResidualConvUnit(nn.Module):
    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.groups=1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        if self.bn == True:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation
        self.skip_add = nn.quantized.FloatFunctional()
    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn == True:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn == True:
            out = self.bn2(out)
        if self.groups > 1:
            out = self.conv_merge(out)
        return self.skip_add.add(out, x)




class FeatureFusionBlock(nn.Module):
    def __init__(
            self,
            features,
            activation,
            deconv=False,
            bn=False,
            expand=False,
            align_corners=True,
            size=None,
            init_alpha=0.5
    ):
        super(FeatureFusionBlock, self).__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.expand = expand
        self.groups = 1
        out_features = features // 2 if expand else features

        # 特征投影层
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=not bn)

        # 残差卷积单元
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

        # 可学习的上采样组件
        if deconv:
            self.upsample = nn.Sequential(
                nn.ConvTranspose2d(
                    features, features,
                    kernel_size=3, stride=2,
                    padding=1, output_padding=1,
                    bias=not bn
                ),
                nn.BatchNorm2d(features) if bn else nn.Identity()
            )
        else:
            self.upsample = None
        self.dafh = DAFH(features, init_alpha=init_alpha)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn=False)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn=False)
        # 量化兼容的加法
        self.skip_add = nn.quantized.FloatFunctional()
        self.size = size

    def forward(self, *xs, size=None):
        # Paper (Eq. 1): F_fuse = RCU1(Z1) + Z2
        # Z1 = fixed input (main path / deeper feature) = xs[0]
        # Z2 = optional input (encoder skip) = xs[1] (assente in HAMF1)

        z1 = xs[0]

        if len(xs) == 2:
            # Allineamento dimensioni: portiamo Z1 alla risoluzione di Z2
            if z1.shape[2:] != xs[1].shape[2:]:
                z1 = nn.functional.interpolate(
                    z1,
                    size=xs[1].shape[2:],
                    mode='bilinear',
                    align_corners=self.align_corners
                )
            output = self.skip_add.add(self.resConfUnit1(z1), xs[1])
        else:
            # HAMF1: solo Z1 — F_fuse = RCU1(Z1)
            output = self.resConfUnit1(z1)

        # Eq. 3: F_attn = RCU2(DAFH(F_fuse))
        output = self.dafh(output)
        output = self.resConfUnit2(output)

        # 4. UPSAMPLING PER IL BLOCCO SUCCESSIVO (Eq. 4)
        if self.deconv:
            output = self.upsample(output)
        else:
            # Upsampling bilineare standard
            target_size = self.size if size is None else size
            if target_size is None:
                output = nn.functional.interpolate(output, scale_factor=2, mode='bilinear', align_corners=self.align_corners)
            else:
                output = nn.functional.interpolate(output, size=target_size, mode='bilinear', align_corners=self.align_corners)

        return self.out_conv(output)