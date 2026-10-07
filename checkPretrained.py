import torch

# Percorso al tuo file dei pesi
checkpoint_path = '/home/dev/MAFENet/checkpoints/depth_anything_v2_vitl.pth'

# Carica il dizionario dei pesi
try:
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    
    # Prendi tutte le chiavi (nomi dei parametri)
    keys = state_dict.keys()
    
    # Filtra quelle che contengono "pretrained"
    pretrained_keys = [k for k in keys if 'pretrained' in k]
    
    print(f"Totale parametri nel file: {len(keys)}")
    print(f"Parametri con la stringa 'pretrained': {len(pretrained_keys)}")
    
    if len(pretrained_keys) > 0:
        print("\nPrime 5 chiavi con 'pretrained':")
        for k in pretrained_keys[:5]:
            print(f"  - {k}")
    else:
        print("\nATTENZIONE: Nessuna chiave contiene 'pretrained'!")
        print("Ecco le prime 10 chiavi effettive presenti nel file:")
        for k in list(keys)[:10]:
            print(f"  - {k}")

except Exception as e:
    print(f"Errore nel caricamento: {e}")