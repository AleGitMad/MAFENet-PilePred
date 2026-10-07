import cv2
import torch
import os
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from .transform import Resize, NormalizeImage, PrepareForNet, Crop
import numpy as np


def normalize_dsm_min_zero(depth, valid_threshold=-50.0, invalid_value=-1.0):
    """Shift a DSM so the minimum valid value becomes 0."""
    depth = depth.astype(np.float32)
    valid_mask = depth > valid_threshold

    if np.any(valid_mask):
        depth_min = np.min(depth[valid_mask])
        depth[valid_mask] = depth[valid_mask] - depth_min

    depth[~valid_mask] = invalid_value
    return depth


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

        depth = np.nan_to_num(depth, nan=-1.0)
        depth = normalize_dsm_min_zero(depth)

        sample = self.transform({'image': image, 'depth': depth})

        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        
        # --- FIX BUG #2: Maschera robusta ---
        # I pixel validi sono quelli <= 80 E > 0 (escludendo così i -1.0 dei NaN)
        sample['valid_mask'] = (sample['depth'] <= 80)
        
        return sample
    
    def __len__(self):
        return len(self.img_path)