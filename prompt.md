considera il seguente script di training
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
            checkpoint = torch.load(args.resume_from, map_location='cpu')
            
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
            if rank == 0 and i % 500 == 0: 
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
lanciato con:
```bash
#!/bin/bash
now=$(date +"%Y%m%d_%H%M%S")

# Hyperparameters
EPOCHS=100
BS=4
GPUS=1 # Change this to the number of GPUs you have
# LR=0.00002
LR=0.000005
ENCODER=vitl
DATASET=vkitti # hypersim or vkitti
IMG_SIZE=518
# MIN_DEPTH=0.001
MIN_DEPTH=0.001
MAX_DEPTH=100.0
PRETRAINED=/home/dev/MAFENet/checkpoints/depth_anything_v2_${ENCODER}.pth
SAVE_PATH=/home/dev/MAFENet/output/dfc19

export CUDA_VISIBLE_DEVICES=1 #seleziona gpu1

mkdir -p $SAVE_PATH
mv $SAVE_PATH/*.0 $SAVE_PATH/old/

# --- LOGICA DI RESUME AUTOMATICO ---
CHECKPOINT_FILE="$SAVE_PATH/models/280426_1807.pth"
RESUME_ARG=""

if [ -f "$CHECKPOINT_FILE" ]; then
    echo "--------------------------------------------------------"
    echo "Checkpoint trovato! Riprendo il training da: $CHECKPOINT_FILE"
    echo "--------------------------------------------------------"
    RESUME_ARG="--resume-from $CHECKPOINT_FILE"
    
    # Se riprendi, potresti voler spostare i vecchi eventi di Tensorboard 
    # per non sovrapporre i grafici, oppure lasciarli per vederli continuati.
    # Se vuoi pulire Tensorboard ad ogni ripartenza (non consigliato se vuoi continuità):
    # mv $SAVE_PATH/events.out.tfevents.* $SAVE_PATH/old/ 2>/dev/null
else
    echo "--------------------------------------------------------"
    echo "Nessun checkpoint trovato. Inizio nuovo training."
    echo "--------------------------------------------------------"
    # Se è un nuovo training, puliamo i vecchi log di tensorboard (i file .0)
    mv $SAVE_PATH/*.0 $SAVE_PATH/old/ 2>/dev/null
fi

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
    --pretrained-from $PRETRAINED \
    2>&1 | tee -a $SAVE_PATH/logs/$now.log
```
ottengo i seguenti risultati in training (log troncato):
```log
[2026-04-28 18:07:28,630][    INFO] {'bs': 4,
 'dataset': 'vkitti',
 'encoder': 'vitl',
 'epochs': 100,
 'grad_weight': 0.25,
 'img_size': 518,
 'local_rank': 0,
 'loss': 'l1grad',
 'lr': 5e-06,
 'max_depth': 100.0,
 'min_depth': 0.001,
 'ngpus': 1,
 'port': None,
 'pretrained_from': '/home/dev/MAFENet/checkpoints/depth_anything_v2_vitl.pth',
 'save_path': '/home/dev/MAFENet/output/dfc19'}

cudnn enabled: True, cudnn benchmark: True
Dataset loaded: 2089 paired samples found.
train samples: 2089
Dataset loaded: 694 paired samples found.
[2026-04-28 18:07:31,945][    INFO] Loss: l1grad (grad_weight=0.25)
[2026-04-28 18:07:31,947][    INFO] ===========> Epoch: 0/100, s1: 0.000
[2026-04-28 18:07:31,947][    INFO] ===========> Epoch: 0/100, MAE: 100.000, rmse: 100.000
[2026-04-28 18:07:38,321][    INFO] DEBUG Iter 0 | Pred Min: 2.12, Max: 2.14 | GT Min: -0.28, Max: 29.50
[2026-04-28 18:07:40,926][    INFO] Iter: 0/522, LR: 0.0000050, Loss: 6.493
[2026-04-28 18:08:15,941][    INFO] Iter: 100/522, LR: 0.0000050, Loss: 7.513
[2026-04-28 18:08:51,591][    INFO] Iter: 200/522, LR: 0.0000050, Loss: 2.620
[2026-04-28 18:09:27,555][    INFO] Iter: 300/522, LR: 0.0000050, Loss: 4.436
[2026-04-28 18:10:03,524][    INFO] Iter: 400/522, LR: 0.0000050, Loss: 11.167
[2026-04-28 18:10:39,462][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 8.14 | GT Min: -0.53, Max: 25.16
[2026-04-28 18:10:39,695][    INFO] Iter: 500/522, LR: 0.0000050, Loss: 1.327
[2026-04-28 18:11:07,889][    INFO] ==========================================================================================
[2026-04-28 18:11:07,890][    INFO]       s1,      MAE,     rmse
[2026-04-28 18:11:07,890][    INFO]    0.017,    2.782,    5.286
[2026-04-28 18:11:07,890][    INFO] ==========================================================================================
[2026-04-28 18:11:09,816][    INFO] ===========> Epoch: 1/100, s1: 0.017
[2026-04-28 18:11:09,816][    INFO] ===========> Epoch: 1/100, MAE: 2.782, rmse: 5.286
[2026-04-28 18:11:10,684][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 13.45 | GT Min: -0.28, Max: 29.50
[2026-04-28 18:11:10,919][    INFO] Iter: 0/522, LR: 0.0000050, Loss: 5.268
[2026-04-28 18:11:46,614][    INFO] Iter: 100/522, LR: 0.0000049, Loss: 6.763
[2026-04-28 18:12:22,420][    INFO] Iter: 200/522, LR: 0.0000049, Loss: 2.058
[2026-04-28 18:12:58,326][    INFO] Iter: 300/522, LR: 0.0000049, Loss: 4.379
[2026-04-28 18:13:34,239][    INFO] Iter: 400/522, LR: 0.0000049, Loss: 10.980
[2026-04-28 18:14:10,182][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 14.32 | GT Min: -0.53, Max: 25.16
[2026-04-28 18:14:10,414][    INFO] Iter: 500/522, LR: 0.0000049, Loss: 1.614
[2026-04-28 18:14:38,620][    INFO] ==========================================================================================
[2026-04-28 18:14:38,621][    INFO]       s1,      MAE,     rmse
[2026-04-28 18:14:38,621][    INFO]    0.024,    2.607,    4.990
[2026-04-28 18:14:38,621][    INFO] ==========================================================================================
[2026-04-28 18:14:40,368][    INFO] ===========> Epoch: 2/100, s1: 0.024
[2026-04-28 18:14:40,368][    INFO] ===========> Epoch: 2/100, MAE: 2.607, rmse: 4.990
[2026-04-28 18:14:41,177][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 14.40 | GT Min: -0.28, Max: 29.50
[2026-04-28 18:14:41,410][    INFO] Iter: 0/522, LR: 0.0000049, Loss: 4.941
[2026-04-28 18:15:17,206][    INFO] Iter: 100/522, LR: 0.0000049, Loss: 6.354
[2026-04-28 18:15:53,103][    INFO] Iter: 200/522, LR: 0.0000049, Loss: 1.707
[2026-04-28 18:16:28,999][    INFO] Iter: 300/522, LR: 0.0000049, Loss: 4.334
[2026-04-28 18:17:04,883][    INFO] Iter: 400/522, LR: 0.0000049, Loss: 10.744
[2026-04-28 18:17:40,656][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 17.10 | GT Min: -0.53, Max: 25.16
[2026-04-28 18:17:40,890][    INFO] Iter: 500/522, LR: 0.0000049, Loss: 1.701
[2026-04-28 18:18:09,043][    INFO] ==========================================================================================
[2026-04-28 18:18:09,043][    INFO]       s1,      MAE,     rmse
[2026-04-28 18:18:09,043][    INFO]    0.030,    2.520,    4.835
[2026-04-28 18:18:09,043][    INFO] ==========================================================================================
[2026-04-28 18:18:10,909][    INFO] ===========> Epoch: 3/100, s1: 0.030
[2026-04-28 18:18:10,909][    INFO] ===========> Epoch: 3/100, MAE: 2.520, rmse: 4.835
[2026-04-28 18:18:11,714][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 13.45 | GT Min: -0.28, Max: 29.50
[2026-04-28 18:18:11,949][    INFO] Iter: 0/522, LR: 0.0000049, Loss: 4.914
[2026-04-28 18:18:47,752][    INFO] Iter: 100/522, LR: 0.0000049, Loss: 6.805
[2026-04-28 18:19:23,692][    INFO] Iter: 200/522, LR: 0.0000048, Loss: 1.652
[2026-04-28 18:19:59,607][    INFO] Iter: 300/522, LR: 0.0000048, Loss: 4.271
[2026-04-28 18:20:37,421][    INFO] Iter: 400/522, LR: 0.0000048, Loss: 10.299
[2026-04-28 18:21:13,279][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 19.90 | GT Min: -0.53, Max: 25.16
[2026-04-28 18:21:13,511][    INFO] Iter: 500/522, LR: 0.0000048, Loss: 1.407
[2026-04-28 18:21:41,625][    INFO] ==========================================================================================
[2026-04-28 18:21:41,625][    INFO]       s1,      MAE,     rmse
[2026-04-28 18:21:41,625][    INFO]    0.033,    2.414,    4.667
[2026-04-28 18:21:41,625][    INFO] ==========================================================================================
...
[2026-04-28 23:48:00,057][    INFO] ===========> Epoch: 97/100, s1: 0.100
[2026-04-28 23:48:00,058][    INFO] ===========> Epoch: 97/100, MAE: 1.391, rmse: 2.874
[2026-04-28 23:48:00,869][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 22.27 | GT Min: -0.28, Max: 29.50
[2026-04-28 23:48:01,103][    INFO] Iter: 0/522, LR: 0.0000002, Loss: 3.515
[2026-04-28 23:48:36,765][    INFO] Iter: 100/522, LR: 0.0000002, Loss: 4.710
[2026-04-28 23:49:12,582][    INFO] Iter: 200/522, LR: 0.0000002, Loss: 0.279
[2026-04-28 23:49:48,425][    INFO] Iter: 300/522, LR: 0.0000002, Loss: 2.968
[2026-04-28 23:50:24,277][    INFO] Iter: 400/522, LR: 0.0000002, Loss: 3.859
[2026-04-28 23:51:00,086][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 25.33 | GT Min: -0.53, Max: 25.16
[2026-04-28 23:51:00,318][    INFO] Iter: 500/522, LR: 0.0000002, Loss: 0.764
[2026-04-28 23:51:28,479][    INFO] ==========================================================================================
[2026-04-28 23:51:28,479][    INFO]       s1,      MAE,     rmse
[2026-04-28 23:51:28,479][    INFO]    0.102,    1.379,    2.847
[2026-04-28 23:51:28,479][    INFO] ==========================================================================================
[2026-04-28 23:51:30,568][    INFO] ===========> Epoch: 98/100, s1: 0.102
[2026-04-28 23:51:30,568][    INFO] ===========> Epoch: 98/100, MAE: 1.379, rmse: 2.847
[2026-04-28 23:51:31,431][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 23.38 | GT Min: -0.28, Max: 29.50
[2026-04-28 23:51:31,665][    INFO] Iter: 0/522, LR: 0.0000001, Loss: 3.487
[2026-04-28 23:52:07,371][    INFO] Iter: 100/522, LR: 0.0000001, Loss: 4.803
[2026-04-28 23:52:43,113][    INFO] Iter: 200/522, LR: 0.0000001, Loss: 0.285
[2026-04-28 23:53:18,935][    INFO] Iter: 300/522, LR: 0.0000001, Loss: 2.937
[2026-04-28 23:53:54,793][    INFO] Iter: 400/522, LR: 0.0000001, Loss: 3.957
[2026-04-28 23:54:30,675][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 27.18 | GT Min: -0.53, Max: 25.16
[2026-04-28 23:54:30,906][    INFO] Iter: 500/522, LR: 0.0000001, Loss: 0.772
[2026-04-28 23:54:59,030][    INFO] ==========================================================================================
[2026-04-28 23:54:59,030][    INFO]       s1,      MAE,     rmse
[2026-04-28 23:54:59,030][    INFO]    0.105,    1.371,    2.828
[2026-04-28 23:54:59,030][    INFO] ==========================================================================================
[2026-04-28 23:55:01,066][    INFO] ===========> Epoch: 99/100, s1: 0.105
[2026-04-28 23:55:01,066][    INFO] ===========> Epoch: 99/100, MAE: 1.371, rmse: 2.828
[2026-04-28 23:55:01,904][    INFO] DEBUG Iter 0 | Pred Min: 0.00, Max: 27.35 | GT Min: -0.28, Max: 29.50
[2026-04-28 23:55:02,139][    INFO] Iter: 0/522, LR: 0.0000001, Loss: 3.532
[2026-04-28 23:55:37,793][    INFO] Iter: 100/522, LR: 0.0000001, Loss: 4.812
[2026-04-28 23:56:13,546][    INFO] Iter: 200/522, LR: 0.0000001, Loss: 0.275
[2026-04-28 23:56:49,324][    INFO] Iter: 300/522, LR: 0.0000000, Loss: 2.924
[2026-04-28 23:57:25,157][    INFO] Iter: 400/522, LR: 0.0000000, Loss: 3.502
[2026-04-28 23:58:00,938][    INFO] DEBUG Iter 500 | Pred Min: 0.00, Max: 23.82 | GT Min: -0.53, Max: 25.16
[2026-04-28 23:58:01,170][    INFO] Iter: 500/522, LR: 0.0000000, Loss: 0.763
[2026-04-28 23:58:29,240][    INFO] ==========================================================================================
[2026-04-28 23:58:29,241][    INFO]       s1,      MAE,     rmse
[2026-04-28 23:58:29,241][    INFO]    0.105,    1.376,    2.850
[2026-04-28 23:58:29,241][    INFO] ==========================================================================================
```
sto riproducendo gli esperimenti di un paper, che riguardano la rete mafenet. sto usando il loro codice (modificato leggermente perché non partiva altrimenti) e il dataset che hanno usato loro (dfc19, caricato con la classe vkitti2 che ti allego).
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
loro avevano questi risultati: s1=0.554, mae=0.637, rmse=1.514
ho dovuto cambiare la loss perchè la loro non funzionava. sono passato da silogloss a quella che vedi ora, ti allego file con le loss:
```python
import torch
from torch import nn

from util.midas_loss import GradientLoss, reduction_batch_based, reduction_image_based


class SiLogLoss(nn.Module):
    """Scale-Invariant Log loss (Eigen 2014). Mantenuta per riprodurre il codice
    ufficiale MAFENet. Con shift +1 per gestire altezze 0 (suolo) in nDSM."""

    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        pred_log = torch.log(torch.clamp(pred[valid_mask], min=1e-4) + 1.0)
        target_log = torch.log(target[valid_mask] + 1.0)

        diff_log = target_log - pred_log

        loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
                          self.lambd * torch.pow(diff_log.mean(), 2))

        return loss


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
ci sono altre loss nella repo, non mi sembrano usate però:
```python
import torch
import torch.nn as nn


def compute_scale_and_shift(prediction, target, mask):
    # system matrix: A = [[a_00, a_01], [a_10, a_11]]
    a_00 = torch.sum(mask * prediction * prediction, (1, 2))
    a_01 = torch.sum(mask * prediction, (1, 2))
    a_11 = torch.sum(mask, (1, 2))

    # right hand side: b = [b_0, b_1]
    b_0 = torch.sum(mask * prediction * target, (1, 2))
    b_1 = torch.sum(mask * target, (1, 2))

    # solution: x = A^-1 . b = [[a_11, -a_01], [-a_10, a_00]] / (a_00 * a_11 - a_01 * a_10) . b
    x_0 = torch.zeros_like(b_0)
    x_1 = torch.zeros_like(b_1)

    det = a_00 * a_11 - a_01 * a_01
    valid = det.nonzero()

    x_0[valid] = (a_11[valid] * b_0[valid] - a_01[valid] * b_1[valid]) / det[valid]
    x_1[valid] = (-a_01[valid] * b_0[valid] + a_00[valid] * b_1[valid]) / det[valid]

    return x_0, x_1


def reduction_batch_based(image_loss, M):
    # average of all valid pixels of the batch

    # avoid division by 0 (if sum(M) = sum(sum(mask)) = 0: sum(image_loss) = 0)
    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        return torch.sum(image_loss) / divisor


def reduction_image_based(image_loss, M):
    # mean of average of valid pixels of an image

    # avoid division by 0 (if M = sum(mask) = 0: image_loss = 0)
    valid = M.nonzero()

    image_loss[valid] = image_loss[valid] / M[valid]

    return torch.mean(image_loss)


def mse_loss(prediction, target, mask, reduction=reduction_batch_based):

    M = torch.sum(mask, (1, 2))
    res = prediction - target
    image_loss = torch.sum(mask * res * res, (1, 2))

    return reduction(image_loss, 2 * M)


def gradient_loss(prediction, target, mask, reduction=reduction_batch_based):

    M = torch.sum(mask, (1, 2))

    diff = prediction - target
    diff = torch.mul(mask, diff)

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    image_loss = torch.sum(grad_x, (1, 2)) + torch.sum(grad_y, (1, 2))

    return reduction(image_loss, M)


class MSELoss(nn.Module):
    def __init__(self, reduction='batch-based'):
        super().__init__()

        if reduction == 'batch-based':
            self.__reduction = reduction_batch_based
        else:
            self.__reduction = reduction_image_based

    def forward(self, prediction, target, mask):
        return mse_loss(prediction, target, mask, reduction=self.__reduction)


class GradientLoss(nn.Module):
    def __init__(self, scales=4, reduction='batch-based'):
        super().__init__()

        if reduction == 'batch-based':
            self.__reduction = reduction_batch_based
        else:
            self.__reduction = reduction_image_based

        self.__scales = scales

    def forward(self, prediction, target, mask):
        total = 0

        for scale in range(self.__scales):
            step = pow(2, scale)

            total += gradient_loss(prediction[:, ::step, ::step], target[:, ::step, ::step],
                                   mask[:, ::step, ::step], reduction=self.__reduction)

        return total


class ScaleAndShiftInvariantLoss(nn.Module):
    def __init__(self, alpha=0.5, scales=4, reduction='batch-based'):
        super().__init__()

        self.__data_loss = MSELoss(reduction=reduction)
        self.__regularization_loss = GradientLoss(scales=scales, reduction=reduction)
        self.__alpha = alpha

        self.__prediction_ssi = None

    def forward(self, prediction, target, mask):

        scale, shift = compute_scale_and_shift(prediction, target, mask)
        self.__prediction_ssi = scale.view(-1, 1, 1) * prediction + shift.view(-1, 1, 1)

        total = self.__data_loss(self.__prediction_ssi, target, mask)
        if self.__alpha > 0:
            total += self.__alpha * self.__regularization_loss(self.__prediction_ssi, target, mask)

        return total

    def __get_prediction_ssi(self):
        return self.__prediction_ssi

    prediction_ssi = property(__get_prediction_ssi)
```
sono meglio queste? ti allego anche struttura di depth anything importata:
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
        # Testa lineare con ReLU finale: output non-negativo e illimitato.
        # Rimuove la saturazione di Sigmoid * max_depth, dannosa con target nDSM
        # fortemente skewati verso 0 (~62% dei pixel < 3m in DFC2019).
        last_conv = nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0)
        # Bias positivo iniziale (~mediana dataset) per evitare che la ReLU finale
        # parta morta (pre-ReLU < 0 -> gradiente 0).
        nn.init.constant_(last_conv.bias, 2.0)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            last_conv,
            # nn.ReLU(True),
            nn.Softplus()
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

        return depth.squeeze(1)
    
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
e la funzione di valutazione:
```python
import torch


def eval_depth(pred, target, valid_mask):
    assert pred.shape == target.shape

    pred_masked = pred.clone()
    target_masked = target.clone()
    pred_masked[~valid_mask] = 0.0
    target_masked[~valid_mask] = 0.0

    # 2. 处理除零问题：添加微小值避免无穷大
    eps = 1e-6
    valid_pred = pred[valid_mask] + eps
    valid_target = target[valid_mask] + eps

    # 3. 计算阈值指标（s1）
    if len(valid_pred) > 0:
        thresh = torch.max(valid_target / valid_pred, valid_pred / valid_target)
        s1 = torch.sum(thresh < 1.1).float() / len(thresh)
    # 4. 计算MAE和RMSE（包含无效区域的0值）
    diff = pred_masked - target_masked #SBAGLIATO
    # valid_diff = valid_pred - valid_target
    mae = torch.mean(torch.abs(diff))
    rmse = torch.sqrt(torch.mean(diff ** 2))

    return {'s1': s1.item(), 'delta1': delta1.item(), 'MAE': mae.item(), 'rmse': rmse.item()}
```
perché non ottengo i risultati del paper?