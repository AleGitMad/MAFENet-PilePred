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