import os
import shutil
import random

# Percorsi originali
base_path = '/data/waste/volume-estimation/dfc19'
rgb_src = os.path.join(base_path, 'rgb')
ref_src = os.path.join(base_path, 'reference')

# Nuova struttura
target_path = '/data/waste/volume-estimation/dfc19_progetto'
splits = ['train', 'val']
subdirs = ['rgb', 'dsm']

for s in splits:
    for d in subdirs:
        os.makedirs(os.path.join(target_path, s, d), exist_ok=True)

# 1. Ottieni tutti i nomi base (ID) dei file
# Cerchiamo i file RGB e ricaviamo l'ID rimuovendo '_RGB.tif'
all_files = [f.replace('_RGB.tif', '') for f in os.listdir(rgb_src) if f.endswith('_RGB.tif')]
random.seed(42) # Per riproducibilità
random.shuffle(all_files)

# 2. Dividi in Train (75%) e Val (25%) - DFC2019 richiede 2089 train / 699 val
split_idx = 2089 
train_ids = all_files[:split_idx]
val_ids = all_files[split_idx:]

def move_files(ids, split_name):
    print(f"Spostamento file per {split_name}...")
    moved_count = 0
    for file_id in ids:
        # File sorgente
        src_rgb = os.path.join(rgb_src, f"{file_id}_RGB.tif")
        src_agl = os.path.join(ref_src, f"{file_id}_AGL.tif")
        
        # Destinazione (usiamo lo stesso nome per entrambi!)
        dst_rgb = os.path.join(target_path, split_name, 'rgb', f"{file_id}.tif")
        dst_dsm = os.path.join(target_path, split_name, 'dsm', f"{file_id}.tif")
        
        # Verifichiamo che entrambi i file esistano prima di spostare
        if os.path.exists(src_rgb) and os.path.exists(src_agl):
            shutil.move(src_rgb, dst_rgb) # SPOSTA RGB
            shutil.move(src_agl, dst_dsm) # SPOSTA AGL (diventa DSM)
            moved_count += 1
        else:
            print(f"Attenzione: Coppia non trovata per {file_id}, salto...")
    
    print(f"Completato {split_name}: spostate {moved_count} coppie di file.")

# Esegui lo spostamento
move_files(train_ids, 'train')
move_files(val_ids, 'val')

print(f"\nFatto! La nuova struttura è pronta in: {target_path}")
print("I file CLS sono rimasti nella cartella originale 'reference' poiché non sono stati processati.")