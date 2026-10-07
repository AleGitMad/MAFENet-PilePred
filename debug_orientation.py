"""
Script temporaneo per verificare se RGB e DSM sono ruotati/specchiati.
Salva 4 PNG affiancati in ./debug_orientation/:
  - 1_raw_rgb.png   : RGB letto direttamente dal file
  - 2_raw_dsm.png   : DSM letto direttamente dal file (normalizzato per visualizzazione)
  - 3_pipe_rgb.png  : RGB dopo il pipeline del Dataset
  - 4_pipe_dsm.png  : DSM dopo il pipeline del Dataset
Stampa anche shape, min/max e l'orientamento dei file su disco (GeoTIFF).
"""
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.vkitti2 import VKITTI2

DATASET_ROOT = '/data/waste/volume-estimation/dfc19/train/'
OUT_DIR = './debug_orientation'
SAMPLE_IDX = 0  # cambia per provare altre coppie

os.makedirs(OUT_DIR, exist_ok=True)


def save_gray(path, arr):
    """Salva un array 2D normalizzandolo in [0,255] (NaN/sentinel esclusi)."""
    a = arr.astype(np.float32).copy()
    valid = np.isfinite(a) & (a > 0)
    if valid.any():
        vmin, vmax = a[valid].min(), a[valid].max()
        a = np.where(valid, (a - vmin) / max(vmax - vmin, 1e-6), 0.0)
    else:
        a = np.zeros_like(a)
    cv2.imwrite(path, (a * 255).astype(np.uint8))


def save_rgb(path, arr_rgb01):
    """Salva un'immagine RGB in [0,1] come PNG (cv2 vuole BGR)."""
    bgr = cv2.cvtColor((arr_rgb01 * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def main():
    ds = VKITTI2(DATASET_ROOT, 'train', size=(518, 518))
    rgb_path = ds.img_path[SAMPLE_IDX]
    dsm_path = ds.depth_path[SAMPLE_IDX]
    print(f'[paths]\n  RGB: {rgb_path}\n  DSM: {dsm_path}')

    # --- 1) lettura raw, esattamente come fa il dataset ---
    raw_rgb_bgr = cv2.imread(rgb_path)
    raw_rgb = cv2.cvtColor(raw_rgb_bgr, cv2.COLOR_BGR2RGB) / 255.0
    raw_dsm = cv2.imread(dsm_path, cv2.IMREAD_ANYDEPTH)

    print(f'[raw shapes] rgb={raw_rgb.shape} dsm={raw_dsm.shape}')
    print(f'[raw dsm stats] min={np.nanmin(raw_dsm):.3f} max={np.nanmax(raw_dsm):.3f} '
          f'nan={np.isnan(raw_dsm).sum()}')

    save_rgb(os.path.join(OUT_DIR, '1_raw_rgb.png'), raw_rgb)
    save_gray(os.path.join(OUT_DIR, '2_raw_dsm.png'), raw_dsm)

    # --- 2) sample dopo il pipeline del Dataset ---
    sample = ds[SAMPLE_IDX]
    img_t = sample['image']      # tensor (3, H, W), normalizzato
    dep_t = sample['depth']      # tensor (H, W)
    print(f'[pipe shapes] image={tuple(img_t.shape)} depth={tuple(dep_t.shape)}')

    # denormalizza l'immagine in [0,1] solo per la visualizzazione
    img_np = img_t.numpy().transpose(1, 2, 0)  # (H, W, 3)
    mn, mx = img_np.min(), img_np.max()
    img_np = (img_np - mn) / max(mx - mn, 1e-6)
    save_rgb(os.path.join(OUT_DIR, '3_pipe_rgb.png'), img_np)
    save_gray(os.path.join(OUT_DIR, '4_pipe_dsm.png'), dep_t.numpy())

    # --- 3) figura riassuntiva 2x2 ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(raw_rgb); axes[0, 0].set_title(f'1) RAW RGB {raw_rgb.shape[:2]}')
    axes[0, 1].imshow(raw_dsm, cmap='magma'); axes[0, 1].set_title(f'2) RAW DSM {raw_dsm.shape}')
    axes[1, 0].imshow(img_np); axes[1, 0].set_title(f'3) PIPE RGB {img_np.shape[:2]}')
    axes[1, 1].imshow(dep_t.numpy(), cmap='magma'); axes[1, 1].set_title(f'4) PIPE DSM {tuple(dep_t.shape)}')
    for ax in axes.ravel():
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'overview.png'), dpi=120)
    plt.close(fig)

    # --- 4) prova a leggere i metadati GeoTIFF (orientamento georef) ---
    try:
        import rasterio
        with rasterio.open(rgb_path) as r:
            print(f'[geotiff RGB] transform={r.transform}  crs={r.crs}')
        with rasterio.open(dsm_path) as r:
            print(f'[geotiff DSM] transform={r.transform}  crs={r.crs}')
    except Exception as e:
        print(f'[geotiff] rasterio non disponibile o errore: {e}')

    print(f'\n[done] output in {OUT_DIR}/')


if __name__ == '__main__':
    main()
