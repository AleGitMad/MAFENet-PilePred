import argparse
import csv
import logging
import os

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.vkitti2 import VKITTI2
from depth_anything_v2.dptnew import DepthAnythingV2
from util.metric import eval_depth
from util.utils import init_log


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def build_model(encoder, max_depth):
    return DepthAnythingV2(**{**MODEL_CONFIGS[encoder], 'max_depth': max_depth})


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in ('model_state_dict', 'state_dict', 'model', 'net'):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    return checkpoint


def strip_module_prefix(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict

    if any(key.startswith('module.') for key in state_dict.keys()):
        return {key.replace('module.', '', 1): value for key, value in state_dict.items()}

    return state_dict


def load_checkpoint(model, checkpoint_path, device='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    incompatible = model.load_state_dict(state_dict, strict=False)
    return checkpoint, incompatible


def main():
    parser = argparse.ArgumentParser(description='Evaluate a Depth Anything V2 DSM checkpoint on rgb/dsm folders')
    parser.add_argument('--data-root', type=str, default='/data/waste/volume-estimation/dfc19/val/',
                        help='root folder that contains rgb/ and dsm/')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='path to the .pth checkpoint to evaluate')
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--img-size', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='CUDA device index to use when --device is not set')
    parser.add_argument('--min-depth', type=float, default=0.0,
                        help='minimum DSM value considered valid during evaluation')
    parser.add_argument('--max-depth', type=float, default=80.0,
                        help='maximum DSM value considered valid during evaluation')
    parser.add_argument('--device', type=str, default=None,
                        help='cuda, cpu, or leave empty for automatic selection')
    parser.add_argument('--csv-out', type=str, default='',
                        help='optional path to save per-sample metrics as CSV')

    args = parser.parse_args()

    logger = init_log('eval', logging.INFO)
    logger.propagate = 0

    cudnn.enabled = True
    cudnn.benchmark = True

    if args.device is None:
        if torch.cuda.is_available():
            device = f'cuda:{args.gpu_id}'
        else:
            device = 'cpu'
    else:
        device = args.device

    if device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(device))

    dataset = VKITTI2(args.data_root, 'val', size=(args.img_size, args.img_size))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == 'cuda'),
        drop_last=False,
    )

    model = build_model(args.encoder, max_depth=args.max_depth)
    _, incompatible = load_checkpoint(model, args.checkpoint, device='cpu')
    model = model.to(device).eval()

    logger.info('Loaded checkpoint: %s', args.checkpoint)
    logger.info('Missing keys: %d | Unexpected keys: %d', len(incompatible.missing_keys), len(incompatible.unexpected_keys))
    if incompatible.missing_keys:
        logger.info('First missing keys: %s', incompatible.missing_keys[:10])
    if incompatible.unexpected_keys:
        logger.info('First unexpected keys: %s', incompatible.unexpected_keys[:10])
    logger.info('Evaluating on %s', args.data_root)

    totals = {'s1': 0.0, 'delta1': 0.0, 'MAE': 0.0, 'rmse': 0.0}
    nsamples = 0
    per_sample_rows = []

    with torch.no_grad():
        for batch_idx, sample in enumerate(loader):
            images = sample['image'].to(device).float()
            depths = sample['depth'].to(device).float()
            valid_masks = sample['valid_mask'].to(device)

            preds = model(images)
            preds = F.interpolate(preds[:, None], depths.shape[-2:], mode='bilinear', align_corners=True)[:, 0]

            batch_size = images.shape[0]
            for batch_item in range(batch_size):
                pred = preds[batch_item]
                depth = depths[batch_item]
                valid_mask = valid_masks[batch_item]

                eval_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
                if eval_mask.sum().item() < 10:
                    continue

                metrics = eval_depth(pred, depth, eval_mask)
                for key in totals:
                    totals[key] += float(metrics[key])
                nsamples += 1

                if args.csv_out:
                    per_sample_rows.append({
                        'sample_index': nsamples,
                        's1': metrics['s1'],
                        'delta1': metrics['delta1'],
                        'MAE': metrics['MAE'],
                        'rmse': metrics['rmse'],
                    })

            if (batch_idx + 1) % 10 == 0:
                logger.info('Processed %d batches, valid samples: %d', batch_idx + 1, nsamples)

    if nsamples == 0:
        raise RuntimeError('No valid samples were found. Check the DSM range and dataset paths.')

    averages = {key: value / nsamples for key, value in totals.items()}

    logger.info('=' * 88)
    logger.info('Samples evaluated: %d', nsamples)
    logger.info('s1: %.4f | delta1: %.4f | MAE: %.4f | rmse: %.4f',
                averages['s1'], averages['delta1'], averages['MAE'], averages['rmse'])
    logger.info('=' * 88)

    print('RESULTS')
    print(f"samples={nsamples}")
    print(f"s1={averages['s1']:.6f}")
    print(f"delta1={averages['delta1']:.6f}")
    print(f"MAE={averages['MAE']:.6f}")
    print(f"rmse={averages['rmse']:.6f}")

    if args.csv_out:
        csv_dir = os.path.dirname(args.csv_out)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)

        with open(args.csv_out, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['sample_index', 's1', 'delta1', 'MAE', 'rmse'])
            writer.writeheader()
            writer.writerows(per_sample_rows)

        logger.info('Saved per-sample metrics to %s', args.csv_out)


if __name__ == '__main__':
    main()