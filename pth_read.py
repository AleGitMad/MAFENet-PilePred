import torch
from depth_anything_v2.dpt2 import DepthAnythingV2

model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
model = DepthAnythingV2(**model_configs['vits'])
# 加载.pth文件
#pth_path = '/home/zq/data_dick/data2/vitpth/latest2.pth'
pth_path = '/home/zq/data_dick/data2/pth/latest.pth'
#pth_path = '/home/zq/data_dick/data2/vitpth/depth_anything_v2_vitl.pth'
model.load_state_dict(torch.load(pth_path, map_location='cpu'), strict=False)

for name, param in model.named_parameters():
    if 'pretrained.blocks.0.mlp.fc1' in name:
        print(f"Weight of {name}:")
        print(param.data)

