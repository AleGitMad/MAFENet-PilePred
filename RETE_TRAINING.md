# Guida Dettagliata alla Rete di Training (`trainnew.py`)

Questo documento descrive nel dettaglio l'architettura della rete neurale, il flusso dei dati e la logica di training utilizzata in `trainnew.py`.

---

## 1. Panoramica dell'Architettura

La rete addestrata è una variante di **Depth Anything V2**, modificata per la stima metrica della profondità (in questo contesto, l'estrazione di DSM - Digital Surface Model).

L'architettura si compone di due macro-blocchi:

1. **Encoder**: `DINOv2` (Vision Transformer pre-addestrato) — estrae feature multilivello dall'immagine.
2. **Decoder (Depth Head)**: `DPTHead` (Dense Prediction Transformer) — ricostruisce la mappa di profondità a partire dalle feature dell'encoder.

La classe principale è **`DepthAnythingV2`** (definita in `depth_anything_v2/dptnew.py`).

---

## 2. Inizializzazione della Rete (`trainnew.py`)

### 2.1 Configurazione del Modello

In `trainnew.py` (righe 115-121), la rete viene istanziata in base all'encoder scelto (`vits`, `vitb`, `vitl`, `vitg`):

```python
model_configs = {
    'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}
model = DepthAnythingV2(**{**model_configs[args.encoder], 'max_depth': args.max_depth})
```

| Encoder | Dimensione Embedding | Profondità (blocchi) | Teste Attenzione | `features` DPT | `out_channels` |
|---------|---------------------|----------------------|------------------|----------------|----------------|
| `vits`  | 384                 | 12                   | 6                | 64             | [48,96,192,384] |
| `vitb`  | 768                 | 12                   | 12               | 128            | [96,192,384,768] |
| `vitl`  | 1024                | 24                   | 16               | 256            | [256,512,1024,1024] |
| `vitg`  | 1536                | 40                   | 24               | 384            | [1536,1536,1536,1536] |

### 2.2 Caricamento Pesi Pre-addestrati

Il modello viene inizializzato con i pesi di **DINOv2** (encoder) scaricati dal checkpoint ufficiale (`depth_anything_v2_vitl.pth`):

```python
model.load_state_dict(
    {k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k},
    strict=False
)
```

> **Nota**: solo i parametri il cui nome contiene `'pretrained'` (cioè l'encoder DINOv2) vengono caricati. I pesi della `DPTHead` sono inizializzati da zero con le strategie di default di PyTorch.

### 2.3 Congelamento dell'Encoder (Freeze)

```python
for name, param in model.named_parameters():
    if "pretrained" in name:
        param.requires_grad = False   # Encoder congelato
    else:
        param.requires_grad = True    # Head addestrabile
```

Questo significa che durante il training **solo i parametri della DPTHead vengono aggiornati**, mentre l'encoder rimane fisso (feature extractor). Questo è un tipico approccio di *transfer learning*.

### 2.4 Ottimizzatore con Learning Rate Differenziato

```python
optimizer = AdamW([
    {'params': [p for n, p in model.named_parameters() if 'pretrained' in n], 'lr': args.lr},
    {'params': [p for n, p in model.named_parameters() if 'pretrained' not in n], 'lr': args.lr * multiplier_value}
], lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
```

- **Encoder**: usa `lr = args.lr` (default `5e-5`), ma essendo congelato il gradiente non scorre.
- **Head**: usa `lr = args.lr * multiplier_value` (default `10.0`, quindi `5e-4`). Questo moltiplicatore permette alla testa appena inizializzata di apprendere più velocemente.

Lo scheduler polinomiale aggiorna il LR ad ogni iterazione:

```python
lr = args.lr * (1 - iters / total_iters) ** 0.9
optimizer.param_groups[0]["lr"] = lr               # encoder
optimizer.param_groups[1]["lr"] = lr * multiplier_value  # head
```

---

## 3. Il Flusso Forward Pass

### 3.1 `DepthAnythingV2.forward()`

File: `depth_anything_v2/dptnew.py` (righe 194-201)

```python
def forward(self, x):
    patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
    features = self.pretrained.get_intermediate_layers(
        x,
        self.intermediate_layer_idx[self.encoder],
        return_class_token=True
    )
    depth = self.depth_head(features, patch_h, patch_w) * self.max_depth
    return depth.squeeze(1)
```

Flusso:
1. Calcola il numero di patch dividendo altezza e larghezza per 14 (patch size di DINOv2).
2. Estrae feature da **4 layer intermedi** dell'encoder.
3. Passa le feature alla `DPTHead`.
4. Moltiplica l'output per `max_depth` (default 100) per convertire il valore sigmoid in metri.
5. Rimuove la dimensione del canale (`squeeze(1)`), restituendo tensore di forma `[B, H, W]`.

### 3.2 Layer Intermedi Estratti

Per ogni encoder, vengono estratti i seguenti layer (indici 0-based):

| Encoder | Layer Estratti | Note |
|---------|----------------|------|
| `vits`  | [2, 5, 8, 11]  | Ultimi 4 dei 12 blocchi |
| `vitb`  | [2, 5, 8, 11]  | Ultimi 4 dei 12 blocchi |
| `vitl`  | [4, 11, 17, 23]| 4 layer distribuiti sui 24 blocchi |
| `vitg`  | [9, 19, 29, 39]| 4 layer distribuiti sui 40 blocchi |

Queste feature rappresentano la piramide multiscala che alimenta il decoder DPT.

---

## 4. Encoder: DINOv2 (`dinov2.py`)

### 4.1 Architettura Generale

L'encoder è un **Vision Transformer (ViT)** pre-addestrato con DINOv2. La classe principale è `DinoVisionTransformer`.

Configurazione usata (funzione `DINOv2()` in `dinov2.py`):
- `img_size=518`
- `patch_size=14`
- `init_values=1.0` (LayerScale abilitato)
- `ffn_layer="mlp"` (o `swiglufused` per `vitg`)
- `num_register_tokens=0`
- `interpolate_offset=0.1`

### 4.2 Patch Embedding (`patch_embed.py`)

```python
self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
```

- Input: immagine `[B, 3, H, W]`
- L'immagine viene divisa in patch 14×14 tramite una convoluzione 2D.
- Output: tensori di token `[B, N, embed_dim]` dove `N = (H/14) * (W/14)`.

### 4.3 Token Speciali e Positional Embedding

```python
self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
```

- **`cls_token`**: token di classificazione concatenato all'inizio della sequenza.
- **`pos_embed`**: embedding posizionale appreso, interpolato bicubicamente se la risoluzione di input differisce da quella di training.

La funzione `interpolate_pos_encoding()` gestisce immagini di dimensione arbitraria (multiplo di 14).

### 4.4 Blocchi Transformer (`block.py`)

Ogni blocco Transformer (`Block` / `NestedTensorBlock`) è composto da:

1. **LayerNorm** (`norm1`)
2. **Multi-Head Self-Attention** (`attn`) — classe `MemEffAttention` (ottimizzata con xFormers)
3. **LayerScale** (`ls1`) — scala i residui (init_values=1.0)
4. **DropPath** (`drop_path1`) — stochastic depth (regolarizzazione)
5. **LayerNorm** (`norm2`)
6. **FFN/MLP** (`mlp`) — `Mlp` standard o `SwiGLUFFNFused`
7. **LayerScale** (`ls2`)
8. **DropPath** (`drop_path2`)

Formula del blocco:
```
x = x + drop_path1(ls1(attn(norm1(x))))
x = x + drop_path2(ls2(mlp(norm2(x))))
```

### 4.5 Estrazione Feature Intermedie

```python
def get_intermediate_layers(self, x, n, return_class_token=True, norm=True):
    ...
    outputs = [self.norm(out) for out in outputs]
    class_tokens = [out[:, 0] for out in outputs]
    outputs = [out[:, 1 + self.num_register_tokens:] for out in outputs]
    if return_class_token:
        return tuple(zip(outputs, class_tokens))
```

Per ogni layer richiesto, restituisce:
- **Patch tokens**: `[B, N, embed_dim]` (dove `N = patch_h * patch_w`)
- **CLS token**: `[B, embed_dim]`

---

## 5. Decoder: DPT Head (`dptnew.py`)

### 5.1 Proiezione Feature (`projects` + `resize_layers`)

Il DPTHead riceve 4 tensori di feature dall'encoder, uno per ogni layer intermedio.

**Passaggi per ogni feature map `i`:**

1. **Proiezione 1×1** (`projects[i]`):
   ```python
   x = self.projects[i](x)  # Conv2d: embed_dim -> out_channels[i]
   ```

2. **Ridimensionamento spaziale** (`resize_layers[i]`):
   | Livello | Operazione | Fattore | Note |
   |---------|------------|---------|------|
   | 1 | `ConvTranspose2d(4, stride=4)` | ×4 | Upsampling aggressivo per layer basso |
   | 2 | `ConvTranspose2d(2, stride=2)` | ×2 | Upsampling medio |
   | 3 | `Identity()` | ×1 | Risoluzione naturale |
   | 4 | `Conv2d(3, stride=2, padding=1)` | ×0.5 | Downsampling per layer alto |

Dopo questi passaggi, tutte e 4 le feature map vengono portate alla **stessa risoluzione spaziale** (pari alla risoluzione del layer 3, cioè `patch_h × patch_w`).

### 5.2 Scratch Module (`_make_scratch`)

File: `depth_anything_v2/util/blocks1.py`

```python
scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, padding=1, bias=False)
scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, padding=1, bias=False)
...
```

Dopo il ridimensionamento, ogni feature map passa attraverso un **Refinement Network** (`layerX_rn`) che proietta tutte le feature nello stesso spazio (`features=256` per `vitl`).

### 5.3 Feature Fusion Blocks (`FeatureFusionBlock`)

I blocchi `refinenet4`, `refinenet3`, `refinenet2`, `refinenet1` costituiscono il **decoder a piramide** che fonde le feature dall'alto verso il basso (top-down).

#### Struttura di `FeatureFusionBlock`:

```
Input: Z1 (feature dal livello superiore/deeper) + opzionale Z2 (skip connection encoder)

1. F_fuse = RCU1(Z1) + Z2  (se Z2 esiste)
2. F_attn = RCU2(DAFH(F_fuse))
3. Upsample(F_attn)        (ConvTranspose3x3 o bilineare)
4. OutConv(1×1)
```

#### DAFH — Dynamic Attention Fusion Head

File: `depth_anything_v2/util/blocks1.py` (righe 29-113)

Questo è il blocco di **attenzione ibrida** introdotto dalla modifica MAFENet.

Per ogni gruppo di canali (`groups = min(factor, channels // 8)`):

- **Branch I (Depthwise Path)**: estrae feature locali fine-grained tramite convoluzione depthwise + pointwise.
- **Branch II (Spatial Path)**: genera una maschera di attenzione spaziale 3×3 + sigmoid.
- **Channel Attention (SE-style)**: due moduli di channel attention separati per i due branch.
- **Fusione adattiva**:
  ```python
  alpha = self.alpha.clamp(0.0, 1.0)
  fused_attn = alpha * ca1 + (1 - alpha) * ca2
  enhanced = group_x * fused_attn
  ```

**Parametro `init_alpha` per livello:**

| Blocco | `init_alpha` | Significato |
|--------|--------------|-------------|
| `refinenet4` (HAMF1) | 0.0 | Priorità al Branch-II (semantica/spaziale) |
| `refinenet3` (HAMF2) | 0.0 | Priorità al Branch-II |
| `refinenet2` (HAMF3) | 1.0 | Priorità al Branch-I (fine-grained/dettagli) |
| `refinenet1` (HAMF4) | 1.0 | Priorità al Branch-I |

Questo schema permette ai livelli più profondi del decoder di concentrarsi sul contesto semantico, e a quelli più superficiali sui dettagli geometrici.

### 5.4 Output Head

```python
self.scratch.output_conv1 = nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1)
self.scratch.output_conv2 = nn.Sequential(
    nn.Conv2d(128, 32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(True),
    nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
    nn.Sigmoid()
)
```

1. `output_conv1`: riduce i canali da 256 a 128.
2. Interpolazione bilineare alla risoluzione originale: `(patch_h * 14, patch_w * 14)`.
3. `output_conv2`: proietta a 1 canale + **Sigmoid** (output in `[0, 1]`).
4. Moltiplicazione per `max_depth` (100) per ottenere i metri reali.

---

## 6. Dataset e Preprocessing

### 6.1 Dataset: `VKITTI2`

File: `dataset/vkitti2.py`

Il dataset si aspetta una struttura di cartelle:
```
/path/to/data/
├── rgb/
│   └── ... (immagini .png/.jpg/.tif)
└── dsm/
    └── ... (file DSM corrispondenti, stessa struttura relativa)
```

**Preprocessing del DSM:**
```python
def normalize_dsm_min_zero(depth, valid_threshold=-50.0, invalid_value=-1.0):
    valid_mask = depth > valid_threshold
    if np.any(valid_mask):
        depth_min = np.min(depth[valid_mask])
        depth[valid_mask] = depth[valid_mask] - depth_min
    depth[~valid_mask] = invalid_value
    return depth
```

- I pixel non validi (valori molto bassi) vengono shiftati a `-1.0`.
- Il DSM viene normalizzato portando il minimo valido a `0`.

### 6.2 Trasformazioni (`dataset/transform.py`)

Pipeline di trasformazione:

1. **Resize**:
   - `keep_aspect_ratio=True`
   - `ensure_multiple_of=14` (richiesto da DINOv2)
   - `resize_method='lower_bound'` (l'output è almeno grande quanto `size`)
   - Interpolazione immagine: `cv2.INTER_CUBIC`
   - Interpolazione depth: `cv2.INTER_NEAREST`

2. **NormalizeImage**:
   ```python
   mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
   ```

3. **PrepareForNet**:
   - Permuta l'immagine da `HWC` a `CHW`
   - Converte in `float32` contigui

4. **Crop** (solo in training):
   - Crop casuale alla dimensione `size` (es. 512×512)

### 6.3 Maschera di Validità

```python
sample['valid_mask'] = (sample['depth'] <= 80)
```

Considera validi tutti i pixel con profondità ≤ 80 metri (i pixel a `-1.0` risultano automaticamente invalidi).

---

## 7. Training Loop (`trainnew.py`)

### 7.1 Data Augmentation

Unica augmentazione on-the-fly:
```python
if random.random() < 0.5:
    img = img.flip(-1)      # flip orizzontale
    depth = depth.flip(-1)
    valid_mask = valid_mask.flip(-1)
```

### 7.2 Forward e Calcolo Loss

```python
pred = model(img)
loss = criterion(pred, depth, (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth))
```

La maschera finale esclude:
- Pixel invalidi (`valid_mask == 0`)
- Pixel con profondità < `min_depth` (default 0.1m)
- Pixel con profondità > `max_depth` (default 100m)

### 7.3 Funzioni di Loss Disponibili

| Loss | Classe | File | Descrizione |
|------|--------|------|-------------|
| `silog` | `SiLogLoss` | `util/loss.py` | Scale-Invariant Log Loss con protezione anti-NaN |
| `l1grad` | `L1GradientLoss` | `util/loss.py` | L1 mascherata + GradientLoss multi-scala (raccomandata per DSM) |
| `geminiSiLog` | `MetricDSMLoss` | `util/loss.py` | Combina StableSiLog + termine L1 per ancoraggio metrico |

#### `L1GradientLoss` (raccomandata)

```python
L1GradientLoss(grad_weight=0.25, scales=4)
```
- **`MaskedL1Loss`**: errore assoluto medio in metri (allineato a MAE).
- **`GradientLoss`**: penalizza le differenze di gradiente su 4 scale (preserva i contorni degli edifici).

#### `GradientLoss` (dettaglio)

File: `util/midas_loss.py`

Calcola il gradiente spaziale della differenza predizione-GT su `scales` livelli (sottocampionamento a passi 1, 2, 4, 8):

```python
for scale in range(self.__scales):
    step = pow(2, scale)
    total += gradient_loss(pred[:, ::step, ::step], target[:, ::step, ::step], mask)
```

### 7.4 Logging e Debug

Ogni 100 iterazioni, il training logga su TensorBoard:
- Immagine RGB denormalizzata
- DSM Ground Truth (colorizzato, mascherato)
- Predizione della rete (colorizzata)
- Valori min/max di predizione e GT (per scovare NaN o valori fuori scala)

---

## 8. Validazione

### 8.1 Forward di Valutazione

```python
with torch.no_grad():
    pred_batch = model(img)
    pred_batch = F.interpolate(pred_batch[:, None], gt_depth.shape[-2:], mode='bilinear', align_corners=True)[:, 0]
    pred_batch = torch.clamp(pred_batch, min=0.0)
```

La predizione viene interpolata alla risoluzione della ground truth e clampata a 0 (evita valori negativi).

### 8.2 Metriche (`util/metric.py`)

Per ogni immagine del batch:

```python
eval_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
cur_results = eval_depth(pred, depth, valid_mask)
```

Metriche calcolate:
- **`s1`**: percentuale di pixel dove `max(pred/gt, gt/pred) < 1.1` (accuratezza al 10%)
- **`delta1`**: percentuale di pixel dove `max(pred/gt, gt/pred) < 1.25`
- **`MAE`**: Mean Absolute Error (include pixel non validi come 0)
- **`rmse`**: Root Mean Squared Error

> **Nota**: la funzione `eval_depth` attuale maschera i pixel invalidi a 0 prima di calcolare MAE/RMSE, il che include l'errore anche sui pixel non validi.

---

## 9. Mappa dei File e dei Blocchi

| File | Classe/Funzione | Ruolo |
|------|----------------|-------|
| `trainnew.py` | `main()` | Loop di training, inizializzazione, logging |
| `depth_anything_v2/dptnew.py` | `DepthAnythingV2` | Modello completo (wrapper) |
| `depth_anything_v2/dptnew.py` | `DPTHead` | Decoder DPT con HAMF/DAFH |
| `depth_anything_v2/dinov2.py` | `DINOv2`, `DinoVisionTransformer` | Encoder ViT pre-addestrato |
| `depth_anything_v2/dinov2_layers/patch_embed.py` | `PatchEmbed` | Convoluzione patch 14×14 |
| `depth_anything_v2/dinov2_layers/block.py` | `Block`, `NestedTensorBlock` | Blocchi Transformer |
| `depth_anything_v2/dinov2_layers/attention.py` | `MemEffAttention` | Self-attention (ottimizzata xFormers) |
| `depth_anything_v2/dinov2_layers/layer_scale.py` | `LayerScale` | Scala i residui |
| `depth_anything_v2/dinov2_layers/drop_path.py` | `DropPath` | Stochastic depth |
| `depth_anything_v2/util/blocks1.py` | `FeatureFusionBlock` | Blocco di fusione feature top-down |
| `depth_anything_v2/util/blocks1.py` | `DAFH` | Dynamic Attention Fusion Head (core della modifica) |
| `depth_anything_v2/util/blocks1.py` | `ResidualConvUnit` | Unità convoluzionale residuale |
| `dataset/vkitti2.py` | `VKITTI2` | Dataset per DSM |
| `dataset/transform.py` | `Resize`, `NormalizeImage`, `Crop`, `PrepareForNet` | Preprocessing immagini |
| `util/loss.py` | `SiLogLoss`, `L1GradientLoss`, `MetricDSMLoss` | Funzioni di loss |
| `util/midas_loss.py` | `GradientLoss` | Gradient loss multi-scala (da MiDaS) |
| `util/metric.py` | `eval_depth` | Calcolo metriche di valutazione |

---

## 10. Riepilogo del Flusso Dati

```
Input Image [B, 3, H, W]
    │
    ▼
[Dataset] Resize → Normalize → Crop → Tensor
    │
    ▼
[Encoder DINOv2]
  PatchEmbed (Conv2d 14×14)
    ↓
  + cls_token + pos_embed
    ↓
  Transformer Blocks × N
    ↓
  Estrazione 4 layer intermedi
    ↓
[Feature maps: 4 tensori (patch_tokens, cls_token)]
    │
    ▼
[DPTHead]
  Project (1×1 Conv) + Resize (Up/Down-sample)
    ↓
  Scratch Refinement (layerX_rn)
    ↓
  FeatureFusionBlock × 4 (top-down)
    ├── DAFH (attenzione ibrida adattiva)
    ├── ResidualConvUnit
    └── Upsample (ConvTranspose o bilineare)
    ↓
  Output Conv (3×3 → 1×1) + Sigmoid
    ↓
  × max_depth
    │
    ▼
Output Depth [B, H, W] (metri)
    │
    ▼
[Criterion] Loss su pixel validi mascherati
```

---

## 11. Note Importanti per il Training

1. **Congelamento encoder**: solo la testa DPT viene addestrata. Se si vuole fare *fine-tuning* anche dell'encoder, rimuovere il blocco `param.requires_grad = False`.

2. **Normalization vs Metric Depth**: l'output è `sigmoid(x) * max_depth`. Il modello non predice profondità in scala logaritmica ma lineare, grazie al Sigmoid finale.

3. **Min/Max Depth**: i pixel con depth < 0.1m o > 100m vengono esclusi dalla loss. Questo è importante per i dataset dove il suolo è a 0m (nDSM).

4. **Gradient Clipping**: nel codice è commentato (`clip_grad_norm_`), ma può essere utile riattivarlo se si verificano esplosioni del gradiente.

5. **Resume**: il checkpoint salva `epoch`, `model_state_dict`, `optimizer_state_dict` e `previous_best`. È possibile caricare solo i pesi (`--start_epoch`) o ripartire completamente.
