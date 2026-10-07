# import os
# import numpy as np
# # import tifffile as tiff # o 'import cv2' o 'from PIL import Image'
# import cv2

# path_to_dsm = '/data/waste/volume-estimation/dfc23/track2/train/dsm' # Cambia col tuo percorso
# files = [f for f in os.listdir(path_to_dsm) if f.endswith('.tif')]

# global_max = -float('inf')
# global_min = float('inf')

# print(f"Analizzando {len(files)} file...")

# for f in files:
#     img = cv2.imread(os.path.join(path_to_dsm, f), cv2.IMREAD_UNCHANGED)
    
#     # Rimuovi eventuali valori di "NoData" (spesso sono -9999 o 0)
#     # se il tuo dataset usa dei flag per i dati mancanti
#     valid_data = img[img > -50] # Esempio: escludi valori assurdi
    
#     if valid_data.size > 0:
#         current_max = np.max(valid_data)
#         current_min = np.min(valid_data)
        
#         if current_max > global_max:
#             global_max = current_max
#         if current_min < global_min:
#             global_min = current_min

# print(f"Valore MASSIMO trovato: {global_max:.2f}")
# print(f"Valore MINIMO trovato: {global_min:.2f}")

# - - - - - - - - - - -

# import os
# import numpy as np
# import cv2
# from tqdm import tqdm # se ce l'hai, per vedere la barra di avanzamento

# path_to_dsm = '/data/waste/volume-estimation/dfc19/train/dsm' 
# files = [f for f in os.listdir(path_to_dsm) if f.endswith('.tif')]

# count_with_negatives = 0
# total_negative_pixels = 0
# total_pixels = 0
# min_found = 0

# print(f"Analizzando {len(files)} file...")

# for f in tqdm(files):
#     img = cv2.imread(os.path.join(path_to_dsm, f), cv2.IMREAD_UNCHANGED)
    
#     neg_mask = img < 0
#     if np.any(neg_mask):
#         count_with_negatives += 1
#         total_negative_pixels += np.sum(neg_mask)
#         min_found = min(min_found, np.min(img))
    
#     total_pixels += img.size

# percentage_files = (count_with_negatives / len(files)) * 100
# percentage_pixels = (total_negative_pixels / total_pixels) * 100

# print(f"\n--- RISULTATI ---")
# print(f"File con almeno un valore < 0: {count_with_negatives} su {len(files)} ({percentage_files:.2f}%)")
# print(f"Percentuale totale di pixel < 0: {percentage_pixels:.4f}%")
# print(f"Valore minimo assoluto trovato: {min_found:.2f}")

# import cv2
# import numpy as np

# img = cv2.imread('/data/waste/volume-estimation/dfc19/train/dsm/JAX_004_007.tif', cv2.IMREAD_UNCHANGED)
# img_valid = img[img > -50] # escludi NoData

# percentuale_zero = np.sum(np.isclose(img_valid, 0, atol=0.1)) / img_valid.size * 100
# print(f"Percentuale di pixel vicini a zero: {percentuale_zero:.2f}%")
# print(f"Valore medio (approssimativo) del suolo: {np.percentile(img_valid, 10):.2f}")

# import cv2
# import numpy as np
# import os
# from tqdm import tqdm

# path_to_dsm = '/data/waste/volume-estimation/dfc19/train/dsm/'
# files = [f for f in os.listdir(path_to_dsm) if f.endswith('.tif')]

# results_zero_pct = []
# results_ground_level = []
# max_vals = []
# min_vals = []

# print(f"Analisi di {len(files)} file in corso...")

# for f in tqdm(files):
#     img = cv2.imread(os.path.join(path_to_dsm, f), cv2.IMREAD_UNCHANGED)
    
#     if img is None:
#         continue
        
#     # Escludi NoData (solitamente valori molto bassi come -9999)
#     img_valid = img[img > -500] 
    
#     if img_valid.size == 0:
#         continue

#     # 1. Calcola percentuale di pixel a zero (tipico di nDSM)
#     pct_zero = np.sum(np.isclose(img_valid, 0, atol=0.1)) / img_valid.size * 100
#     results_zero_pct.append(pct_zero)
    
#     # 2. Calcola il 10° percentile (altezza del suolo in quel tile)
#     ground = np.percentile(img_valid, 10)
#     results_ground_level.append(ground)
    
#     # 3. Estremi
#     max_vals.append(np.max(img_valid))
#     min_vals.append(np.min(img_valid))

# # Statistiche finali
# avg_zero_pct = np.mean(results_zero_pct)
# avg_ground = np.mean(results_ground_level)
# std_ground = np.std(results_ground_level) # Fondamentale per capire se il suolo cambia tra i file
# global_max = np.max(max_vals)
# global_min = np.min(min_vals)

# print(f"\n--- RISULTATI AGGREGATI ---")
# print(f"Percentuale media di pixel a ZERO: {avg_zero_pct:.2f}%")
# print(f"Altezza media del SUOLO (10° percentile): {avg_ground:.2f} metri")
# print(f"Deviazione Standard del suolo: {std_ground:.2f} metri")
# print(f"Valore MASSIMO assoluto trovato: {global_max:.2f} metri")
# print(f"Valore MINIMO assoluto trovato: {global_min:.2f} metri")

# print(f"\n--- DIAGNOSI ---")
# if avg_zero_pct > 20:
#     print(">>> Conclusione: Stai usando nDSM (Altezze relative).")
#     print("    Il suolo è già a zero. Puoi usare min_depth=0 e max_depth=80.")
# elif std_ground > 2.0:
#     print(">>> Conclusione: Stai usando DSM (Altezze assolute).")
#     print("    Il suolo cambia quota tra un file e l'altro. Il paper MAFENet normalizza questi dati.")
#     print(f"    Dovrai usare min_depth={global_min:.1f} e max_depth={global_max:.1f} nel config.")
# else:
#     print(">>> Situazione ambigua. Controlla se 'Altezza media del suolo' è vicina a zero.")

# - - - - - - - - - - - - - - -

import cv2
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

path_to_dsm = '/data/waste/volume-estimation/dfc23/track2/train/dsm/'
files = [f for f in os.listdir(path_to_dsm) if f.endswith('.tif')]

# Liste per statistiche globali
all_max_vals = []
all_min_vals = []
all_percentiles_95 = []
all_percentiles_99 = []

# Contatori per distribuzione
thresholds = [10, 20, 40, 60, 80, 100, 150, 210]
counts = {t: 0 for t in thresholds}
counts['oltre_210'] = 0
total_pixels_analysed = 0

print(f"Analisi approfondita di {len(files)} file in corso...")

for f in tqdm(files):
    img = cv2.imread(os.path.join(path_to_dsm, f), cv2.IMREAD_UNCHANGED)
    
    if img is None:
        continue
        
    # Escludi NoData (solitamente -9999 o valori estremi negativi)
    img_valid = img[img > -500].flatten()
    
    if img_valid.size == 0:
        continue

    total_pixels_analysed += img_valid.size
    
    # Estremi del file
    all_max_vals.append(np.max(img_valid))
    all_min_vals.append(np.min(img_valid))
    
    # Percentili alti (per capire dove si concentra la maggior parte dei dati)
    all_percentiles_95.append(np.percentile(img_valid, 95))
    all_percentiles_99.append(np.percentile(img_valid, 99))
    
    # Distribuzione delle altezze
    for t in thresholds:
        counts[t] += np.sum(img_valid > t)
    counts['oltre_210'] += np.sum(img_valid > 210)

# Calcolo medie e percentuali
avg_max = np.mean(all_max_vals)
avg_p95 = np.mean(all_percentiles_95)
avg_p99 = np.mean(all_percentiles_99)
global_max_absolute = np.max(all_max_vals)

print(f"\n" + "="*50)
print(f"--- ANALISI DISTRIBUZIONE ALTEZZE (DFC19) ---")
print(f"="*50)
print(f"Valore MASSIMO assoluto nel dataset: {global_max_absolute:.2f} m")
print(f"Valore MASSIMO medio per tile:       {avg_max:.2f} m")
print(f"95° Percentile medio (altezza top):  {avg_p95:.2f} m")
print(f"99° Percentile medio (altezza picchi): {avg_p99:.2f} m")
print(f"-"*50)

print(f"Percentuale di punti sopra le soglie:")
for t in thresholds:
    pct = (counts[t] / total_pixels_analysed) * 100
    print(f"  > {t}m:  {pct:8.4f}%")
pct_oltre = (counts['oltre_210'] / total_pixels_analysed) * 100
print(f"  > 210m: {pct_oltre:8.4f}%")

print(f"\n--- DIAGNOSI PER TRAINING ---")
if avg_p99 < 40:
    print(">>> SUGGERIMENTO: Il tuo max_depth (210) è TROPPO ALTO.")
    print("    Il 99% dei tuoi dati è sotto i 40m. Usando 210, comprimi la precisione")
    print("    del modello in un range minuscolo. Prova max_depth: 50 o 80.")
elif pct_oltre < 0.001:
    print(f">>> SUGGERIMENTO: Quasi nessun punto supera i 210m.")
    print(f"    Il valore medio dei picchi è {avg_p99:.1f}m. Imposta max_depth vicino a questo valore.")

if np.mean(all_min_vals) > 50:
    print("\n[!] ATTENZIONE: Il valore minimo medio è molto alto (>50m).")
    print("    Stai usando quote DSM assolute (altezza sul livello del mare).")
    print("    MAFENet e Depth Anything lavorano meglio con altezze relative (nDSM).")
    print("    Dovresti sottrarre il DTM dal DSM prima del training.")