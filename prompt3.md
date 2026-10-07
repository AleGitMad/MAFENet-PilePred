sto cercando di riprodurre i risultati di un paper di una rete (mafenet) per la stima del dsm a partire da immagini satellitari. la rete sulla seguente architettura:
```python
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose

from .dinov2 import DINOv2
from .util.blocks1 import FeatureFusionBlock, _make_scratch
from .util.transform import Resize, NormalizeImage, PrepareForNet

def _make_fusion_block(features, use_bn, size=None, init_alpha=0.5):
    # Paper Eq. 4: F_up = Deconv3x3(F_attn) — upsampling appreso, non bilineare
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=True,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
        init_alpha=init_alpha,
    )


class ConvBlock(nn.Module):
    def __init__(self, in_feature, out_feature):
        super().__init__()
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_feature, out_feature, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_feature),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv_block(x)


class DPTHead(nn.Module):
    def __init__(
        self, 
        in_channels, 
        features=256, 
        use_bn=False, 
        out_channels=[256, 512, 1024, 1024], 
        use_clstoken=False
    ):
        super(DPTHead, self).__init__()
        
        self.use_clstoken = use_clstoken
        
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in out_channels
        ])
        
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(
                in_channels=out_channels[0],
                out_channels=out_channels[0],
                kernel_size=4,
                stride=4,
                padding=0),
            nn.ConvTranspose2d(
                in_channels=out_channels[1],
                out_channels=out_channels[1],
                kernel_size=2,
                stride=2,
                padding=0),
            nn.Identity(),
            nn.Conv2d(
                in_channels=out_channels[3],
                out_channels=out_channels[3],
                kernel_size=3,
                stride=2,
                padding=1)
        ])

        if use_clstoken:
            self.readout_projects = nn.ModuleList()
            for _ in range(len(self.projects)):
                self.readout_projects.append(
                    nn.Sequential(
                        nn.Linear(2 * in_channels, in_channels),
                        nn.GELU()))

        self.scratch = _make_scratch(
            out_channels,
            features,
            groups=1,
            expand=False,
        )
        
        self.scratch.stem_transpose = None
        
        # Paper Sez. III-B: alpha = 0 in HAMF1/HAMF2 (priorita' Branch-II / semantica),
        # alpha = 1 in HAMF3/HAMF4 (priorita' Branch-I / fine-grained).
        # Mappatura DPT-style: refinenet4=HAMF1, refinenet3=HAMF2, refinenet2=HAMF3, refinenet1=HAMF4.
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn, init_alpha=0.0)  # HAMF1
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn, init_alpha=0.0)  # HAMF2
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn, init_alpha=1.0)  # HAMF3
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn, init_alpha=1.0)  # HAMF4
        
        head_features_1 = features
        head_features_2 = 32
        
        self.scratch.output_conv1 = nn.Conv2d(head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1)
        # # Testa lineare con ReLU finale: output non-negativo e illimitato.
        # # Rimuove la saturazione di Sigmoid * max_depth, dannosa con target nDSM
        # # fortemente skewati verso 0 (~62% dei pixel < 3m in DFC2019).
        # last_conv = nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0)
        # # Bias positivo iniziale (~mediana dataset) per evitare che la ReLU finale
        # # parta morta (pre-ReLU < 0 -> gradiente 0).
        # nn.init.constant_(last_conv.bias, 2.0)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
            # last_conv,
            # nn.ReLU(True),
            # # nn.Softplus()
            # nn.ReLU()
        )
    
    def forward(self, out_features, patch_h, patch_w):
        out = []
        for i, x in enumerate(out_features):
            if self.use_clstoken:
                x, cls_token = x[0], x[1]
                readout = cls_token.unsqueeze(1).expand_as(x)
                x = self.readout_projects[i](torch.cat((x, readout), -1))
            else:
                x = x[0]

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            
            out.append(x)
        
        layer_1, layer_2, layer_3, layer_4 = out
        #print("1形状：", layer_1.shape)
        #print("2形状：", layer_2.shape)
        #print("3形状：", layer_3.shape)
        #print("4形状：", layer_4.shape)
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        #print("1形状：", layer_1_rn.shape)
        #print("2形状：", layer_2_rn.shape)
        #print("3形状：", layer_3_rn.shape)
        #print("4形状：", layer_4_rn.shape)
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])        
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        
        out = self.scratch.output_conv1(path_1)
        out = F.interpolate(out, (int(patch_h * 14), int(patch_w * 14)), mode="bilinear", align_corners=True)
        out = self.scratch.output_conv2(out)
        
        return out


class DepthAnythingV2(nn.Module):
    def __init__(
        self, 
        encoder='vitl', 
        features=256, 
        out_channels=[256, 512, 1024, 1024], 
        use_bn=False, 
        use_clstoken=False,
        max_depth=100.0
    ):
        super(DepthAnythingV2, self).__init__()
        
        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11],
            'vitl': [4, 11, 17, 23], 
            'vitg': [9, 19, 29, 39]
        }
        
        self.max_depth = max_depth
        
        self.encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)
        self.depth_head = DPTHead(self.pretrained.embed_dim, features, use_bn, out_channels=out_channels, use_clstoken=use_clstoken)
    
    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14

        features = self.pretrained.get_intermediate_layers(x, self.intermediate_layer_idx[self.encoder], return_class_token=True)

        # Testa ora produce direttamente l'altezza in metri (no sigmoid * max_depth).
        depth = self.depth_head(features, patch_h, patch_w)

        # return depth.squeeze(1)
        return depth.squeeze(1) * self.max_depth
    
    @torch.no_grad()
    def infer_image(self, raw_image, input_size=518):
        image, (h, w) = self.image2tensor(raw_image, input_size)
        
        depth = self.forward(image)
        
        depth = F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=True)[0, 0]
        
        return depth.cpu().numpy()
    
    def image2tensor(self, raw_image, input_size=518):        
        transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        
        h, w = raw_image.shape[:2]
        
        image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
        
        image = transform({'image': image})['image']
        image = torch.from_numpy(image).unsqueeze(0)
        
        DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        image = image.to(DEVICE)

        return image, (h, w)
```
con anche:
```python
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

from functools import partial
import math
import logging
from typing import Sequence, Tuple, Union, Callable

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.nn.init import trunc_normal_

from .dinov2_layers import Mlp, PatchEmbed, SwiGLUFFNFused, MemEffAttention, NestedTensorBlock as Block


logger = logging.getLogger("dinov2")


def named_apply(fn: Callable, module: nn.Module, name="", depth_first=True, include_root=False) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


class BlockChunk(nn.ModuleList):
    def forward(self, x):
        for b in self:
            x = b(x)
        return x


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=None,  # for layerscale: None or 0 => no layerscale
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=Block,
        ffn_layer="mlp",
        block_chunks=1,
        num_register_tokens=0,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    ):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            proj_bias (bool): enable bias for proj in attn if True
            ffn_bias (bool): enable bias for ffn if True
            drop_path_rate (float): stochastic depth rate
            drop_path_uniform (bool): apply uniform drop rate across blocks
            weight_init (str): weight init scheme
            init_values (float): layer-scale init values
            embed_layer (nn.Module): patch embedding layer
            act_layer (nn.Module): MLP activation layer
            block_fn (nn.Module): transformer block class
            ffn_layer (str): "mlp", "swiglu", "swiglufused" or "identity"
            block_chunks: (int) split block sequence into block_chunks units for FSDP wrap
            num_register_tokens: (int) number of extra cls tokens (so-called "registers")
            interpolate_antialias: (str) flag to apply anti-aliasing when interpolating positional embeddings
            interpolate_offset: (float) work-around offset to apply when interpolating positional embeddings
        """
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 1
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.interpolate_antialias = interpolate_antialias
        self.interpolate_offset = interpolate_offset

        self.patch_embed = embed_layer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        assert num_register_tokens >= 0
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim)) if num_register_tokens else None
        )

        if drop_path_uniform is True:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        if ffn_layer == "mlp":
            logger.info("using MLP layer as FFN")
            ffn_layer = Mlp
        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            logger.info("using SwiGLU layer as FFN")
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            logger.info("using Identity layer as FFN")

            def f(*args, **kwargs):
                return nn.Identity()

            ffn_layer = f
        else:
            raise NotImplementedError

        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                init_values=init_values,
            )
            for i in range(depth)
        ]
        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                # this is to keep the block index consistent if we chunk the block list
                chunked_blocks.append([nn.Identity()] * i + blocks_list[i : i + chunksize])
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.init_weights()

    def init_weights(self):
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)
        named_apply(init_weights_vit_timm, self)

    def interpolate_pos_encoding(self, x, w, h):
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        # we add a small number to avoid floating point error in the interpolation
        # see discussion at https://github.com/facebookresearch/dino/issues/8
        # DINOv2 with register modify the interpolate_offset from 0.1 to 0.0
        w0, h0 = w0 + self.interpolate_offset, h0 + self.interpolate_offset
        # w0, h0 = w0 + 0.1, h0 + 0.1
        
        sqrt_N = math.sqrt(N)
        sx, sy = float(w0) / sqrt_N, float(h0) / sqrt_N
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(sqrt_N), int(sqrt_N), dim).permute(0, 3, 1, 2),
            scale_factor=(sx, sy),
            # (int(w0), int(h0)), # to solve the upsampling shape issue
            mode="bicubic",
            antialias=self.interpolate_antialias
        )
        
        assert int(w0) == patch_pos_embed.shape[-2]
        assert int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def prepare_tokens_with_masks(self, x, masks=None):
        B, nc, w, h = x.shape
        x = self.patch_embed(x)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)

        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.interpolate_pos_encoding(x, w, h)

        if self.register_tokens is not None:
            x = torch.cat(
                (
                    x[:, :1],
                    self.register_tokens.expand(x.shape[0], -1, -1),
                    x[:, 1:],
                ),
                dim=1,
            )

        return x

    def forward_features_list(self, x_list, masks_list):
        x = [self.prepare_tokens_with_masks(x, masks) for x, masks in zip(x_list, masks_list)]
        for blk in self.blocks:
            x = blk(x)

        all_x = x
        output = []
        for x, masks in zip(all_x, masks_list):
            x_norm = self.norm(x)
            output.append(
                {
                    "x_norm_clstoken": x_norm[:, 0],
                    "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
                    "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(self, x, masks=None):
        if isinstance(x, list):
            return self.forward_features_list(x, masks)

        x = self.prepare_tokens_with_masks(x, masks)

        for blk in self.blocks:
            x = blk(x)

        x_norm = self.norm(x)
        return {
            "x_norm_clstoken": x_norm[:, 0],
            "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
            "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
            "x_prenorm": x,
            "masks": masks,
        }

    def _get_intermediate_layers_not_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        # If n is an int, take the n last blocks. If it's a list, take them
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def _get_intermediate_layers_chunked(self, x, n=1):
        x = self.prepare_tokens_with_masks(x)
        output, i, total_block_len = [], 0, len(self.blocks[-1])
        # If n is an int, take the n last blocks. If it's a list, take them
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for block_chunk in self.blocks:
            for blk in block_chunk[i:]:  # Passing the nn.Identity()
                x = blk(x)
                if i in blocks_to_take:
                    output.append(x)
                i += 1
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take
        reshape: bool = False,
        return_class_token: bool = False,
        norm=True
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]]]:
        if self.chunked_blocks:
            outputs = self._get_intermediate_layers_chunked(x, n)
        else:
            outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs = [self.norm(out) for out in outputs]
        class_tokens = [out[:, 0] for out in outputs]
        outputs = [out[:, 1 + self.num_register_tokens:] for out in outputs]
        if reshape:
            B, _, w, h = x.shape
            outputs = [
                out.reshape(B, w // self.patch_size, h // self.patch_size, -1).permute(0, 3, 1, 2).contiguous()
                for out in outputs
            ]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

    def forward(self, *args, is_training=False, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_norm_clstoken"])


def init_weights_vit_timm(module: nn.Module, name: str = ""):
    """ViT weight initialization, original timm impl (for reproducibility)"""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def vit_small(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=MemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_base(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=MemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_large(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=MemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_giant2(patch_size=16, num_register_tokens=0, **kwargs):
    """
    Close to ViT-giant, with embed-dim 1536 and 24 heads => embed-dim per head 64
    """
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1536,
        depth=40,
        num_heads=24,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=MemEffAttention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def DINOv2(model_name):
    model_zoo = {
        "vits": vit_small, 
        "vitb": vit_base, 
        "vitl": vit_large, 
        "vitg": vit_giant2
    }
    
    return model_zoo[model_name](
        img_size=518,
        patch_size=14,
        init_values=1.0,
        ffn_layer="mlp" if model_name != "vitg" else "swiglufused",
        block_chunks=0,
        num_register_tokens=0,
        interpolate_antialias=False,
        interpolate_offset=0.1
    )
```
e anche:
```python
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
```
e moduli di attention:
```python
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging

from torch import Tensor
from torch import nn
import torch.nn.functional as F



logger = logging.getLogger("dinov2")


try:
    from xformers.ops import memory_efficient_attention, unbind, fmha

    XFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("xFormers not available")
    XFORMERS_AVAILABLE = False


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MemEffAttention(Attention):
    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        if not XFORMERS_AVAILABLE:
            assert attn_bias is None, "xFormers is required for nested tensors usage"
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        # x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x
```
il training viene lanciato con il seguente script:
```python
import argparse
import logging
import os
import pprint
import random
from torch import nn
import warnings
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset.kitti import KITTI
from dataset.vkitti2 import VKITTI2
from dataset.hypersim import Hypersim
from depth_anything_v2.dptnew import DepthAnythingV2
from util.dist_helper import setup_distributed
from util.loss import SiLogLoss, L1GradientLoss
from util.metric import eval_depth
from util.utils import init_log

from util.midas_loss import ScaleAndShiftInvariantLoss


parser = argparse.ArgumentParser(description='Depth Anything V2 for Metric Depth Estimation')

parser.add_argument('--encoder', default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
parser.add_argument('--dataset', default='vkitti', choices=['hypersim', 'vkitti'])
parser.add_argument('--img-size', default=512, type=int)
parser.add_argument('--min-depth', default=0.1, type=float)
parser.add_argument('--max-depth', default=100, type=float)
parser.add_argument('--epochs', default=100, type=int)
parser.add_argument('--bs', default=3, type=int)
parser.add_argument('--lr', default=0.0000500, type=float)
parser.add_argument('--pretrained-from', default='/home/dev/MAFENet/checkpoints/depth_anything_v2_vitl.pth', type=str)
parser.add_argument('--save-path', default='/home/dev/MAFENet/checkpoints/', type=str)
parser.add_argument('--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--loss', default='l1grad', choices=['silog', 'l1grad'],
                    help='silog = SiLog (codice ufficiale MAFENet); l1grad = L1 + GradientLoss multi-scala (raccomandata per DSM)')
parser.add_argument('--grad-weight', default=0.25, type=float,
                    help='peso del termine GradientLoss quando --loss=l1grad')
parser.add_argument('--resume-from', default='', type=str, help='percorso del checkpoint da cui riprendere (.pth)')
parser.add_argument('--start-epoch', default=0, type=int, help='epoca da cui iniziare se si caricano solo i pesi')

import matplotlib.pyplot as plt

def colorize(value, vmin=None, vmax=None, cmap='magma'):
    """
    Converte un tensore di profondità [H, W] in un'immagine RGB [3, H, W] colorata.
    """
    value = value.cpu().numpy()
    vmin = value.min() if vmin is None else vmin
    vmax = value.max() if vmax is None else vmax
    
    if vmin != vmax:
        value = (value - vmin) / (vmax - vmin)
    else:
        value = value * 0.
        
    cmapper = plt.get_cmap(cmap)
    value = cmapper(value) # Shape: [H, W, 4]
    value = value[:, :, :3] # Rimuove canale alpha -> [H, W, 3]
    return torch.from_numpy(value).permute(2, 0, 1) # [3, H, W]


def main():
    args = parser.parse_args()
    
    # warnings.simplefilter('ignore', np.RankWarning)
    
    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        writer = SummaryWriter(args.save_path)
    
    cudnn.enabled = True
    cudnn.benchmark = True
    print('cudnn enabled: {}, cudnn benchmark: {}'.format(cudnn.enabled, cudnn.benchmark))
    
    size = (args.img_size, args.img_size)
    if args.dataset == 'hypersim':
        trainset = Hypersim('dataset/splits/hypersim/train.txt', 'train', size=size)
    elif args.dataset == 'vkitti':
        #trainset = VKITTI2('/home/t1/data2/DFC2023/zong/train/', 'train', size=size)
        trainset = VKITTI2('/data/waste/volume-estimation/dfc19/train/', 'train', size=size)
    else:
        raise NotImplementedError
    print('train samples: {}'.format(len(trainset)))

    trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True)
    if args.dataset == 'hypersim':
        valset = Hypersim('dataset/splits/hypersim/val.txt', 'val', size=size)
    elif args.dataset == 'vkitti':
        #valset = KITTI('/home/t1/data2/DFC2023/zong/val/', 'val', size=size)
        valset = VKITTI2('/data/waste/volume-estimation/dfc19/val/', 'val', size=size)
    else:
        raise NotImplementedError

    valloader = DataLoader(valset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DepthAnythingV2(**{**model_configs[args.encoder], 'max_depth': args.max_depth})

    model.load_state_dict({k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k}, strict=False)
    # 冻结权重
    #for name, param in model.named_parameters():
    #    if "pretrained" not in name:
    #        param.requires_grad = False
    #    else:
    #        param.requires_grad = True

    model.cuda(local_rank)
    if args.loss == 'silog':
        criterion = SiLogLoss().cuda(local_rank)
    elif args.loss == 'l1grad':
        criterion = L1GradientLoss(grad_weight=args.grad_weight, scales=4,
                                   reduction='batch-based').cuda(local_rank)
    else:
        raise NotImplementedError(f'unknown loss: {args.loss}')
    if rank == 0:
        logger.info(f'Loss: {args.loss}'
                    + (f' (grad_weight={args.grad_weight})' if args.loss == 'l1grad' else ''))
    optimizer = AdamW([{'params': [param for name, param in model.named_parameters() if 'pretrained' in name], 'lr': args.lr},
                       {'params': [param for name, param in model.named_parameters() if 'pretrained' not in name], 'lr': args.lr * 10.0}],
                      lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    
    total_iters = args.epochs * len(trainloader)
    
    previous_best = {'s1': 0, 'delta1': 0, 'MAE': 100, 'rmse': 100}

    start_epoch = 0

    start_epoch = args.start_epoch # Usa il valore passato da riga di comando come base

    if args.resume_from:
        if os.path.isfile(args.resume_from):
            logger.info(f"==> Caricamento checkpoint: {args.resume_from}")
            checkpoint = torch.load(args.resume_from, map_location='cpu', weights_only=False)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                previous_best = checkpoint['previous_best']
            else:
                # Se carichiamo solo i pesi, start_epoch resta quello di args.start_epoch
                model.load_state_dict(checkpoint)
                logger.info(f"==> Caricati solo pesi. Riparto dall'epoca impostata: {start_epoch}")
        else:
            logger.error(f"==> Nessun file trovato a: {args.resume_from}")
    else:
        # Caricamento pesi pre-addestrati iniziali (Depth Anything V2 originale)
        logger.info(f"==> Caricamento pesi pre-addestrati da: {args.pretrained_from}")
        model.load_state_dict({k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k}, strict=False)
    model.cuda(local_rank)
    
    for epoch in range(start_epoch, args.epochs):
        if rank == 0:
            logger.info('===========> Epoch: {:}/{:}, s1: {:.3f}'.format(epoch, args.epochs, previous_best['s1']))
            logger.info('===========> Epoch: {:}/{:}, MAE: {:.3f}, rmse: {:.3f}'.format(
                            epoch, args.epochs, previous_best['MAE'], previous_best['rmse'], ))
        #trainloader.sampler.set_epoch(epoch + 10)
        model.train()
        total_loss = 0
        
        for i, sample in enumerate(trainloader):
            iters = epoch * len(trainloader) + i
            optimizer.zero_grad()
            
            img, depth, valid_mask = sample['image'].cuda(), sample['depth'].cuda(), sample['valid_mask'].cuda()

            if random.random() < 0.5:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)

            pred = model(img)

            # --- BLOCCO DI DEBUG NEL TRAINING ---
            if rank == 0 and i % 100 == 0: 
                with torch.no_grad(): # Non vogliamo calcolare gradienti per la visualizzazione
                    # 1. Immagine Originale (Denormalizzata)
                    vis_img = img[0].detach().cpu()
                    img_min, img_max = vis_img.min(), vis_img.max()
                    vis_img = (vis_img - img_min) / (img_max - img_min + 1e-8)

                    # 2. Ground Truth (DSM) - Mascherata per vedere solo i pixel validi
                    vis_depth = depth[0].detach().cpu()
                    vis_mask = valid_mask[0].detach().cpu()
                    
                    # Creiamo una versione che mostra i pixel non validi in nero o trasparente
                    gt_color = colorize(vis_depth, vmin=args.min_depth, vmax=args.max_depth)
                    # Opzionale: oscura i pixel non validi nella visualizzazione
                    gt_color = gt_color * vis_mask.unsqueeze(0) 

                    # 3. PREDIZIONE DELLA RETE
                    # Prendiamo la prima predizione del batch
                    vis_pred = pred[0].detach().cpu()
                    pred_color = colorize(vis_pred, vmin=args.min_depth, vmax=args.max_depth)

                    # 4. Invio a Tensorboard
                    iters = epoch * len(trainloader) + i
                    writer.add_image('Debug_Train/1_Image', vis_img, iters)
                    writer.add_image('Debug_Train/2_DSM_GroundTruth', gt_color, iters)
                    writer.add_image('Debug_Train/3_Prediction', pred_color, iters)
                    
                    # Log numerico per scovare NaN o valori fuori scala
                    logger.info(f"DEBUG Iter {i} | Pred Min: {vis_pred.min():.2f}, Max: {vis_pred.max():.2f} | GT Min: {vis_depth.min():.2f}, Max: {vis_depth.max():.2f}")


            loss = criterion(pred, depth, (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth))
            # loss.backward()
            # optimizer.step()

            # RISOLUZIONE BUG #3: 
            # Cambiamo il limite inferiore a un valore molto basso (es. -1.0) 
            # o lo rimuoviamo per includere il suolo (0m) nel training.
            # In nDSM il suolo è 0, quindi depth >= 0.1 lo eliminerebbe.
            # mask = (valid_mask == 1) & (depth <= args.max_depth) & (depth >= 0.0)

            # Se il tuo nDSM ha rumore negativo (es -0.5m), usa:
            # mask = (valid_mask == 1) & (depth >= -1.0) & (depth <= args.max_depth)

            # loss = criterion(pred, depth, mask)

            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            iters = epoch * len(trainloader) + i
            
            lr = args.lr * (1 - iters / total_iters) ** 0.9

            optimizer.param_groups[0]["lr"] = lr
            # optimizer.param_groups[1]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * 10.0
            if rank == 0:
                writer.add_scalar('train/loss', loss.item(), iters)
            
            if rank == 0 and i % 100 == 0:
                logger.info('Iter: {}/{}, LR: {:.7f}, Loss: {:.3f}'.format(i, len(trainloader), optimizer.param_groups[0]['lr'], loss.item()))
        
        model.eval()
        
        results = {'s1': 0.0, 'delta1': 0.0, 'MAE': 0.0, 'rmse': 0.0}
        nsamples = 0
        
        for i, sample in enumerate(valloader):
            img = sample['image'].cuda().float()
            gt_depth = sample['depth'].cuda()
            mask_full = sample['valid_mask'].cuda()
            
            with torch.no_grad():
                pred_batch = model(img)
                # Interpolazione corretta per tutto il batch
                pred_batch = F.interpolate(pred_batch[:, None], gt_depth.shape[-2:], mode='bilinear', align_corners=True)[:, 0]
            
            # Ciclo su ogni immagine nel batch (BS=16 -> 16 immagini)
            for b in range(img.shape[0]):
                pred = pred_batch[b]
                depth = gt_depth[b]
                valid_mask = mask_full[b]
                
                # --- SETTAGGIO MIN_DEPTH ---
                # Usiamo 2.0 metri: sotto questa quota è considerato terreno o rumore.
                # Il paper si focalizza sulla ricostruzione 3D di edifici.
                eval_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
                
                if eval_mask.sum() < 10: # Se non ci sono abbastanza pixel di edifici, salta
                    continue
                
                # Passiamo solo i pixel filtrati (vettori 1D) alla funzione
                # cur_results = eval_depth(pred[eval_mask], depth[eval_mask])
                cur_results = eval_depth(pred, depth, valid_mask)
                for k in results.keys():
                    results[k] += cur_results[k]
                nsamples += 1
        
        if rank == 0 and nsamples > 0:
            # Calcolo medie finali
            final_results = {k: v / nsamples for k, v in results.items()}
            
            logger.info('='*90)
            logger.info('{:>10}, {:>10}, {:>10}, {:>10}'.format('s1', 'delta1', 'MAE', 'rmse'))
            logger.info('{:10.3f}, {:10.3f}, {:10.3f}, {:10.3f}'.format(
                final_results['s1'], final_results['delta1'], final_results['MAE'], final_results['rmse']))
            logger.info('='*90)

        # model.eval()
        
        # results = {'s1': torch.tensor([0.0]).cuda(),
        #            'MAE': torch.tensor([0.0]).cuda(),'rmse': torch.tensor([0.0]).cuda()}
        # nsamples = torch.tensor([0.0]).cuda()
        
        # for i, sample in enumerate(valloader):
            
        #     img, depth, valid_mask = sample['image'].cuda().float(), sample['depth'].cuda()[0], sample['valid_mask'].cuda()[0]
            
        #     # with torch.no_grad():
        #     #     pred = model(img)
        #     #     pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
            
        #     valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            
        #     # if valid_mask.sum() < 10:
        #     #     continue
            
        #     # #dcur_results = eval_depth(pred[valid_mask], depth[valid_mask])
        #     # cur_results = eval_depth(pred, depth, valid_mask)

        #     with torch.no_grad():
        #         pred = model(img)
        #         pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]

        #     # Coerenza con il training: includiamo il suolo nelle metriche
        #     # valid_mask = (valid_mask == 1) & (depth <= args.max_depth)

        #     if valid_mask.sum() < 10:
        #         continue

        #     # La funzione eval_depth ora valuterà anche il terreno
        #     cur_results = eval_depth(pred, depth, valid_mask)
        #     for k in results.keys():
        #         results[k] += cur_results[k]
        #     nsamples += 1
        
        # if rank == 0:
        #     logger.info('==========================================================================================')
        #     logger.info('{:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
        #     logger.info('{:8.3f}, {:8.3f}, {:8.3f}'.format(*tuple([(v / nsamples).item() for v in results.values()])))
        #     logger.info('==========================================================================================')
        #     print()
            
            # --- VISUALIZZAZIONE MIGLIORATA ---
            # 1. Denormalizziamo l'immagine originale per Tensorboard (portiamola in range 0-1)
            img_viz = img[0].cpu()
            img_min, img_max = img_viz.min(), img_viz.max()
            if img_max > img_min:
                img_viz = (img_viz - img_min) / (img_max - img_min)

            # 2. Colora la predizione e la GT
            # Usiamo vmin e vmax dai dati reali se quelli passati sono troppo larghi
            pred_color = colorize(pred, vmin=args.min_depth, vmax=args.max_depth)
            gt_color = colorize(depth, vmin=args.min_depth, vmax=args.max_depth)
            
            # 3. Invia a Tensorboard
            writer.add_image('Visual/1_Image', img_viz, epoch)
            writer.add_image('Visual/2_Prediction', pred_color, epoch)
            writer.add_image('Visual/3_GroundTruth', gt_color, epoch)
            
            # Forza la scrittura su disco
            writer.flush()
            # ----------------------------------

            for name, val in final_results.items():
                writer.add_scalar(f'eval/{name}', val, epoch)
        
            for k in final_results.keys():
                if k in ['s1', 'delta1']: # Metriche di accuratezza (più è alto meglio è)
                    previous_best[k] = max(previous_best[k], final_results[k])
                else:
                    previous_best[k] = min(previous_best[k], final_results[k])


        # torch.save(model.state_dict(), os.path.join(args.save_path, 'latest.pth'))
        if rank == 0:
            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'previous_best': previous_best,
                'args': args
            }
            
            # Salva sempre l'ultimo
            last_path = os.path.join(args.save_path, 'latest.pth')
            torch.save(checkpoint_data, last_path)
            
            # Salva se è il migliore (basato su s1 in questo esempio)
            if final_results['s1'] >= previous_best['s1']:
                best_path = os.path.join(args.save_path, 'best.pth')
                torch.save(checkpoint_data, best_path)
                logger.info(f"Nuovo miglior modello salvato a: {best_path}")

if __name__ == '__main__':
    main()
```
a sua volta avviato con:
```sh
#!/bin/bash
now=$(date +"%Y%m%d_%H%M%S")

# Hyperparameters
EPOCHS=100
BS=20 # 16 nel primo training, 4 nel trainng del paper
GPUS=1 # Change this to the number of GPUs you have
# LR=0.00002
LR=0.000025 # lr 0.000005 * 5
# LR=0.00000017 # lr per riprendere da 100
ENCODER=vitl
DATASET=vkitti # hypersim or vkitti
IMG_SIZE=518
MIN_DEPTH=0.001
MAX_DEPTH=100.0
PRETRAINED=/home/dev/MAFENet/checkpoints/depth_anything_v2_${ENCODER}.pth
SAVE_PATH=/home/dev/MAFENet/output/dfc19

export CUDA_VISIBLE_DEVICES=1 #seleziona gpu1

mkdir -p $SAVE_PATH
mv $SAVE_PATH/*.0 $SAVE_PATH/old/

torchrun --nproc_per_node=$GPUS \
    --master_port=20596 \
    trainnew.py \
    --epochs $EPOCHS \
    --encoder $ENCODER \
    --bs $BS \
    --lr $LR \
    --save-path $SAVE_PATH \
    --dataset $DATASET \
    --img-size $IMG_SIZE \
    --min-depth $MIN_DEPTH \
    --max-depth $MAX_DEPTH \
    --loss 'silog' \
    2>&1 | tee -a $SAVE_PATH/logs/$now.log
```
nel codice ufficiale scaricato dalla repo dei ricercatori, avevamo una loss silogloss, che da sola non funzionava:
```python
class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
        #diff_log = target[valid_mask] - pred[valid_mask]
        loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
                          self.lambd * torch.pow(diff_log.mean(), 2))

        return loss
```
io l'ho cambiata prima con:
```python
class MaskedL1Loss(nn.Module):
    """L1 mascherata, batch-based reduction (consistente con GradientLoss di MiDaS).
    Allineata alle metriche MAE/RMSE riportate dal paper."""

    def __init__(self, reduction='batch-based'):
        super().__init__()
        self._reduction = reduction_batch_based if reduction == 'batch-based' else reduction_image_based

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        diff = torch.abs(pred - target) * valid_mask
        per_sample = torch.sum(diff, dim=(1, 2))
        M = torch.sum(valid_mask, dim=(1, 2))
        return self._reduction(per_sample, M)


class L1GradientLoss(nn.Module):
    """L = L1(pred, gt) + grad_weight * GradientLoss_multi-scala(pred, gt).

    Loss standard in letteratura DSM/height-estimation (DSMNet, IM2ELEVATION,
    IMG2HEIGHT). Ottimizza direttamente l'errore assoluto in metri (allineato a
    MAE/RMSE) e penalizza la differenza di gradiente su 4 scale per preservare
    i contorni degli edifici (utile per la metrica B10)."""

    def __init__(self, grad_weight=0.25, scales=4, reduction='batch-based'):
        super().__init__()
        self.grad_weight = grad_weight
        self.l1 = MaskedL1Loss(reduction=reduction)
        self.grad = GradientLoss(scales=scales, reduction=reduction)

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        return self.l1(pred, target, valid_mask) + self.grad_weight * self.grad(pred, target, valid_mask)
```
e ho ottenuto dei risultati ok, ma molto distanti da quelli del paper (ottenuti: s1 0.105, mae 1.371, rmse 2.828 vs s1 0.5, mae 0.6, rmse 1.5). allora ho provato a rimettere la silogloss modificando in:
```python
class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        
        # Se non ci sono pixel validi, ritorna 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        # 1. PROTEZIONE PRED: Evita il log(0) limitando il minimo a 1e-6 (un millimetro)
        p = torch.clamp(pred[valid_mask], min=1e-6)
        
        # Il target è già protetto dal min_depth = 0.001
        t = target[valid_mask]

        diff_log = torch.log(t) - torch.log(p)
        
        # Calcolo della varianza
        variance = torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2)
        
        # 2. PROTEZIONE RADICE: A causa dell'imprecisione dei float32 di PyTorch, 
        # la varianza potrebbe diventare tipo -0.00000001. La radice quadrata 
        # di un numero negativo dà NaN. Clampiamo a 1e-6.
        loss = torch.sqrt(torch.clamp(variance, min=1e-6))

        return loss
```
con questa il training è partito ma ho ottenuto risultati peggiori (s1 0.050, mae 2.157, rmse 4.300). con s1 intendiamo sempre sotto il 10% di errore (nel paper la metrica è usata cosi). sto sbagliando qualcosa? ti allego anche il codice originale di training che usavano nella repo, da solo non funzionava quindi l'ho modificato come vedi sopra:
```python
import argparse
import logging
import os
import pprint
import random
from torch import nn
import warnings
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset.kitti import KITTI
from dataset.vkitti2 import VKITTI2
from depth_anything_v2.dptnew import DepthAnythingV2
from util.dist_helper import setup_distributed
from util.loss import SiLogLoss
from util.metric import eval_depth
from util.utils import init_log


parser = argparse.ArgumentParser(description='Depth Anything V2 for Metric Depth Estimation')

parser.add_argument('--encoder', default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
parser.add_argument('--dataset', default='vkitti', choices=['hypersim', 'vkitti'])
parser.add_argument('--img-size', default=512, type=int)
parser.add_argument('--min-depth', default=0.1, type=float)
parser.add_argument('--max-depth', default=100, type=float)
parser.add_argument('--epochs', default=100, type=int)
parser.add_argument('--bs', default=3, type=int)
parser.add_argument('--lr', default=0.0000500, type=float)
parser.add_argument('--pretrained-from', default='/home/t1/data2/vitpth/depth_anything_v2_vitl.pth', type=str)
parser.add_argument('--save-path', default='/home/t1/data2/vitpth/pth', type=str)
parser.add_argument('--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


def main():
    args = parser.parse_args()
    
    warnings.simplefilter('ignore', np.RankWarning)
    
    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        writer = SummaryWriter(args.save_path)
    
    cudnn.enabled = True
    cudnn.benchmark = True
    
    size = (args.img_size, args.img_size)
    if args.dataset == 'hypersim':
        trainset = Hypersim('dataset/splits/hypersim/train.txt', 'train', size=size)
    elif args.dataset == 'vkitti':
        #trainset = VKITTI2('/home/t1/data2/DFC2023/zong/train/', 'train', size=size)
        trainset = VKITTI2('/home/t1/data2/2DFC2019/train/', 'train', size=size)
    else:
        raise NotImplementedError

    trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True)
    if args.dataset == 'hypersim':
        valset = Hypersim('dataset/splits/hypersim/val.txt', 'val', size=size)
    elif args.dataset == 'vkitti':
        #valset = KITTI('/home/t1/data2/DFC2023/zong/val/', 'val', size=size)
        valset = KITTI('/home/t1/data2/2DFC2019/val/', 'val', size=size)
    else:
        raise NotImplementedError

    valloader = DataLoader(valset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DepthAnythingV2(**{**model_configs[args.encoder], 'max_depth': args.max_depth})

    model.load_state_dict({k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k}, strict=False)
    # 冻结权重
    #for name, param in model.named_parameters():
    #    if "pretrained" not in name:
    #        param.requires_grad = False
    #    else:
    #        param.requires_grad = True

    model.cuda(local_rank)
    criterion = SiLogLoss().cuda(local_rank)
    optimizer = AdamW([{'params': [param for name, param in model.named_parameters() if 'pretrained' in name], 'lr': args.lr},
                       {'params': [param for name, param in model.named_parameters() if 'pretrained' not in name], 'lr': args.lr * 10.0}],
                      lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    
    total_iters = args.epochs * len(trainloader)
    
    previous_best = {'s1': 0, 'MAE': 100, 'rmse': 100}
    
    for epoch in range(args.epochs):
        if rank == 0:
            logger.info('===========> Epoch: {:}/{:}, s1: {:.3f}'.format(epoch, args.epochs, previous_best['s1']))
            logger.info('===========> Epoch: {:}/{:}, MAE: {:.3f}, rmse: {:.3f}'.format(
                            epoch, args.epochs, previous_best['MAE'], previous_best['rmse'], ))
        #trainloader.sampler.set_epoch(epoch + 10)
        model.train()
        total_loss = 0
        
        for i, sample in enumerate(trainloader):
            optimizer.zero_grad()
            
            img, depth, valid_mask = sample['image'].cuda(), sample['depth'].cuda(), sample['valid_mask'].cuda()

            if random.random() < 0.5:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)

            pred = model(img)
            loss = criterion(pred, depth, (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            iters = epoch * len(trainloader) + i
            
            lr = args.lr * (1 - iters / total_iters) ** 0.9

            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr
            #optimizer.param_groups[1]["lr"] = lr * 10.0
            if rank == 0:
                writer.add_scalar('train/loss', loss.item(), iters)
            
            if rank == 0 and i % 100 == 0:
                logger.info('Iter: {}/{}, LR: {:.7f}, Loss: {:.3f}'.format(i, len(trainloader), optimizer.param_groups[0]['lr'], loss.item()))
        
        model.eval()
        
        results = {'s1': torch.tensor([0.0]).cuda(),
                   'MAE': torch.tensor([0.0]).cuda(),'rmse': torch.tensor([0.0]).cuda()}
        nsamples = torch.tensor([0.0]).cuda()
        
        for i, sample in enumerate(valloader):
            
            img, depth, valid_mask = sample['image'].cuda().float(), sample['depth'].cuda()[0], sample['valid_mask'].cuda()[0]
            
            with torch.no_grad():
                pred = model(img)
                pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
            
            valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            
            if valid_mask.sum() < 10:
                continue
            
            #dcur_results = eval_depth(pred[valid_mask], depth[valid_mask])
            cur_results = eval_depth(pred, depth, valid_mask)
            for k in results.keys():
                results[k] += cur_results[k]
            nsamples += 1
        
        if rank == 0:
            logger.info('==========================================================================================')
            logger.info('{:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
            logger.info('{:8.3f}, {:8.3f}, {:8.3f}'.format(*tuple([(v / nsamples).item() for v in results.values()])))
            logger.info('==========================================================================================')
            print()
            
            for name, metric in results.items():
                writer.add_scalar(f'eval/{name}', (metric / nsamples).item(), epoch)
        
        for k in results.keys():
            if k in ['s1']:
                previous_best[k] = max(previous_best[k], (results[k] / nsamples).item())
            else:
                previous_best[k] = min(previous_best[k], (results[k] / nsamples).item())


        torch.save(model.state_dict(), os.path.join(args.save_path, 'latest.pth'))

if __name__ == '__main__':
    main()
```
la classe vkitti2 è la seguente:
```python
import cv2
import torch
import os
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from .transform import Resize, NormalizeImage, PrepareForNet, Crop
import numpy as np


class VKITTI2(Dataset):
    def __init__(self, filelist_path, mode, size=(518, 518)):
        self.mode = mode
        self.size = size

        rgb_dir = os.path.join(filelist_path, 'rgb')
        dsm_dir = os.path.join(filelist_path, 'dsm')

        self.img_path = []
        self.depth_path = []

        # Estraiamo tutti i file RGB e li ordiniamo per sicurezza
        # Usiamo una lista temporanea per processare i file
        temp_rgb_list = []
        for root, _, files in os.walk(rgb_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                    full_rgb_path = os.path.join(root, file)
                    temp_rgb_list.append(full_rgb_path)
        
        # Ordinamento alfabetico per consistenza
        temp_rgb_list.sort()

        for rgb_p in temp_rgb_list:
            # Ricostruiamo il path del DSM corrispondente
            # 1. Prendiamo il path relativo rispetto a rgb_dir
            rel_path = os.path.relpath(rgb_p, rgb_dir)
            # 2. Lo applichiamo alla cartella dsm_dir
            dsm_p = os.path.join(dsm_dir, rel_path)

            # Verifichiamo se il file DSM esiste effettivamente
            if os.path.exists(dsm_p):
                self.img_path.append(rgb_p)
                self.depth_path.append(dsm_p)
            else:
                print(f"Warning: Missing DSM for image {rgb_p}")

        self.filelist = self.img_path # Per compatibilità con il tuo codice precedente
        
        if len(self.img_path) == 0:
            raise RuntimeError(f"Found 0 images in {rgb_dir}. Check paths!")

        print(f"Dataset loaded: {len(self.img_path)} paired samples found.")

        net_w, net_h = size
        self.transform = Compose([
            Resize(
                width=net_w,
                height=net_h,
                resize_target=True if mode == 'train' else False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ] + ([Crop(size[0])] if self.mode == 'train' else []))
    
    def __getitem__(self, item):
        img_path = self.img_path[item]
        depth_path = self.depth_path[item]

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        
        depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth is None:
            # Fallback o errore
            print(f"Warning: depth {depth_path} is None")
            depth = np.zeros((self.size[1], self.size[0]), dtype=np.float32)

        # --- FIX BUG #2: Gestione NaN ---
        # Sostituiamo i NaN con un valore sentinella (es. -1.0) 
        # prima che cv2.resize li propaghi a tutto il tile.
        depth = np.nan_to_num(depth, nan=-1.0)
        # --------------------------------

        sample = self.transform({'image': image, 'depth': depth})

        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        
        # --- FIX BUG #2: Maschera robusta ---
        # I pixel validi sono quelli <= 80 E > 0 (escludendo così i -1.0 dei NaN)
        sample['valid_mask'] = (sample['depth'] <= 80) & (sample['depth'] > 0)
        
        return sample
    
    def __len__(self):
        return len(self.img_path)
```
anche questa è stata modificata per funzionare, prima era:
```python
import cv2
import torch
import os
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from .transform import Resize, NormalizeImage, PrepareForNet, Crop


class VKITTI2(Dataset):
    def __init__(self, filelist_path, mode, size=(518, 518)):
        
        self.mode = mode
        self.size = size

        # 定义主文件夹路径
        rgb_dir = os.path.join(filelist_path, 'rgb')
        dsm_dir = os.path.join(filelist_path, 'dsm')

        # 初始化列表存储图片路径
        img_path = []
        depth_path = []

        # 遍历rgb文件夹并存储图片路径
        for root, _, files in os.walk(rgb_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):  # 可根据需要调整图片格式
                    img_path.append(os.path.join(root, file))

                    # 遍历dsm文件夹并存储图片路径
        for root, _, files in os.walk(dsm_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):  # 可根据需要调整图片格式
                    depth_path.append(os.path.join(root, file))
        self.filelist = img_path
        self.img_path = img_path
        self.depth_path = depth_path
        net_w, net_h = size
        self.transform = Compose([
            Resize(
                width=net_w,
                height=net_h,
                resize_target=True if mode == 'train' else False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),

            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ] + ([Crop(size[0])] if self.mode == 'train' else []))
    
    def __getitem__(self, item):
        img_path=self.img_path[item]
        image = cv2.imread(img_path)
        if image is None:
            print(f"Error: Unable to load image ")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        depth=self.depth_path[item]
        depth = cv2.imread(depth, cv2.IMREAD_ANYDEPTH)


        #depth = cv2.imread(depth, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        
        sample = self.transform({'image': image, 'depth': depth})

        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        #sample['depth'] = sample['depth']
        #sample['depth'] = torch.div(sample['depth'], 2, rounding_mode='trunc') * 2
        sample['valid_mask'] = (sample['depth'] <= 80)
        
        #sample['image_path'] = self.filelist[item].split(' ')[0]

        return sample

    def __len__(self):
        return len(self.filelist)
```