import argparse
import logging
import os
import pprint
import random
from re import M
from torch import mul, nn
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
from util.loss import SiLogLoss, L1GradientLoss, StableSiLogLoss
from util.metric import eval_depth
from util.utils import init_log

from util.midas_loss import ScaleAndShiftInvariantLoss
from util.loss import MetricDSMLoss

import matplotlib.pyplot as plt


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
parser.add_argument('--loss', default='l1grad', choices=['silog', 'l1grad', 'geminiSiLog', 'stableSiLog'], type=str ,
                    help='silog = SiLog (codice ufficiale MAFENet); l1grad = L1 + GradientLoss multi-scala (raccomandata per DSM)')
parser.add_argument('--grad-weight', default=0.25, type=float,
                    help='peso del termine GradientLoss quando --loss=l1grad')
parser.add_argument('--resume-from', default='', type=str, help='percorso del checkpoint da cui riprendere (.pth)')
parser.add_argument('--start-epoch', default=0, type=int, help='epoca da cui iniziare se si caricano solo i pesi')
parser.add_argument('--multiplier-value', default=10.0, type=float, help='moltiplicatore del learning rate per i parametri non pre-addestrati (testare valori tra 10 e 20)')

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

    # model.load_state_dict({k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k}, strict=False)
    # carica tutto
    model.load_state_dict(torch.load(args.pretrained_from, map_location='cpu'), strict=False)
    # 冻结权重
    # for name, param in model.named_parameters():
    #    if "pretrained" in name:
    #        param.requires_grad = False
    #    else:
    #        param.requires_grad = True
    for name, param in model.named_parameters():
        param.requires_grad = True

    multiplier_value = args.multiplier_value
    model.cuda(local_rank)
    if args.loss == 'silog':
        criterion = SiLogLoss().cuda(local_rank)
    elif args.loss == 'l1grad':
        criterion = L1GradientLoss(grad_weight=args.grad_weight, scales=4,
                                   reduction='batch-based').cuda(local_rank)
    elif args.loss == 'geminiSiLog':
        criterion = MetricDSMLoss().cuda(local_rank)
    elif args.loss == 'stableSiLog':
        criterion = StableSiLogLoss(lambd=0.5, alpha=1.0).cuda(local_rank)
    else:
        raise NotImplementedError(f'unknown loss: {args.loss}')
    if rank == 0:
        logger.info(f'Loss: {args.loss}'
                    + (f' (grad_weight={args.grad_weight})' if args.loss == 'l1grad' else ''))
    optimizer = AdamW([{'params': [param for name, param in model.named_parameters() if 'pretrained' in name], 'lr': args.lr},
                       {'params': [param for name, param in model.named_parameters() if 'pretrained' not in name], 'lr': args.lr * multiplier_value}],
                      lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    
    total_iters = args.epochs * len(trainloader)
    
    previous_best = {'s1': 0, 'delta1': 0, 'MAE': 100, 'rmse': 100}

    start_epoch = 0

    start_epoch = args.start_epoch # Usa il valore passato da riga di comando come base

    if args.resume_from:
        if os.path.isfile(args.resume_from):
            logger.info(f"==> Caricamento checkpoint: {args.resume_from}")
            checkpoint = torch.load(args.resume_from, map_location='cpu', weights_only=False)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                # start_epoch = checkpoint['epoch'] + 1
                # previous_best = checkpoint['previous_best']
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
            if rank == 0 and i % 100 == 0: 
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
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # gradient clipping
            optimizer.step()
            
            total_loss += loss.item()
            
            iters = epoch * len(trainloader) + i
            # warmup_iters = int(0.05 * total_iters)  # 5% warmup
            # if iters < warmup_iters:
            #     lr = args.lr * (iters / warmup_iters)
            # else:
            #     lr = args.lr * (1 - (iters - warmup_iters) / (total_iters - warmup_iters)) ** 0.9
            lr = args.lr * (1 - iters / total_iters) ** 0.9

            optimizer.param_groups[0]["lr"] = lr
            # optimizer.param_groups[1]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * multiplier_value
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

                pred_batch = torch.clamp(pred_batch, min=0.0) # pulisce predizioni negative
            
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
            if final_results['MAE'] <= previous_best['MAE']:
                best_path = os.path.join(args.save_path, 'best.pth')
                torch.save(model.state_dict(), best_path)
                logger.info(f"Nuovo miglior modello salvato a: {best_path}")

if __name__ == '__main__':
    main()