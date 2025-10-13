import torch
from depth_anything_v2.dpt import DepthAnythingV2

model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
def load_model(pth_path):
    # 假设你有一个定义好的模型结构 `MyModel`
    model = DepthAnythingV2(**{**model_configs['vits']})
    model.load_state_dict(torch.load(pth_path, map_location='cpu'), strict=False)
    model.eval()  # 设置为评估模式
    return model


def compare_model_layers(model1, model2):
    state_dict1 = model1.state_dict()
    state_dict2 = model2.state_dict()

    layers_in_model1 = set(state_dict1.keys())
    layers_in_model2 = set(state_dict2.keys())

    layers_only_in_model1 = layers_in_model1 - layers_in_model2
    layers_only_in_model2 = layers_in_model2 - layers_in_model1

    return layers_only_in_model1, layers_only_in_model2


# 加载两个模型
pth_path1 = '/home/zq/data_dick/data2/vitpth/depth_anything_v2_vits.pth'
pth_path2 = '/home/zq/data_dick/data2/pth/latest.pth'

model1 = load_model(pth_path1)
model2 = load_model(pth_path2)

# 比较模型
different_weights = compare_model_layers(model1, model2)

layers_only_in_model1, layers_only_in_model2 = compare_model_layers(model1, model2)

print("只在模型1中存在的层:")
for layer in layers_only_in_model1:
    print(layer)

print("\n只在模型2中存在的层:")
for layer in layers_only_in_model2:
    print(layer)