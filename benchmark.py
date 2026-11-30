import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import BirdDataset, collate_images
from inference import INFERENCE_MODES, Predictor, restore_model
from metrics import binary_iou, logit_threshold, resize_logits
from utils import get_device, write_json


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def compare(predictors, loader, device, threshold, warmup, repeats):
    cutoff = logit_threshold(threshold)
    scores = {name: [] for name in predictors}
    times = {name: [0.0] * repeats for name in predictors}
    warmed_sizes = set()
    for batch, (images, masks, _, shapes) in enumerate(loader):
        inputs = {name: predictor.normalize(images, predictor.channels_last) for name, predictor in predictors.items()}
        if len(images) not in warmed_sizes:
            for name, predictor in predictors.items():
                for _ in range(warmup):
                    predictor.forward(inputs[name])
            warmed_sizes.add(len(images))
        outputs = {}
        for repeat in range(repeats):
            order = list(predictors) if (repeat + batch) % 2 == 0 else reversed(predictors)
            for name in order:
                synchronize(device)
                start = perf_counter()
                outputs[name] = predictors[name].forward(inputs[name])
                synchronize(device)
                times[name][repeat] += perf_counter() - start
        for name, output in outputs.items():
            for logits, mask, shape in zip(output.cpu().numpy(), masks, shapes):
                scores[name].append(binary_iou(resize_logits(logits, shape) >= cutoff, mask))
    count = len(loader.dataset)
    return {
        name: {'mean_iou': float(np.mean(scores[name])), 'ms_per_image': median(times[name]) * 1000 / count,
               'passes_seconds': times[name]}
        for name in predictors
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--fast-mode', choices=INFERENCE_MODES[1:], default='fused')
    parser.add_argument('--image-size', type=int)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--flip', action='store_true')
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error('Use at least one warmup and one timed pass')

    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    model, checkpoint = restore_model(args.weights, device)
    fast_model, _ = restore_model(args.weights, device)
    predictors = {'eager': Predictor(model, device, 'eager', args.flip), args.fast_mode: Predictor(fast_model, device, args.fast_mode, args.flip)}
    val_root = args.data_root / 'val'
    image_size = checkpoint['config']['image_size'] if args.image_size is None else args.image_size
    dataset = BirdDataset(val_root / 'images', image_size, val_root / 'gt')
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_images)
    threshold = checkpoint['config']['threshold'] if args.threshold is None else args.threshold
    modes = compare(predictors, loader, device, threshold, args.warmup, args.repeats)
    eager, fast = modes['eager'], modes[args.fast_mode]
    result = {
        'device': str(device), 'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'torch': str(torch.__version__), 'experiment': checkpoint['config']['name'], 'epoch': checkpoint['epoch'],
        'images': len(dataset), 'image_size': image_size, 'batch_size': args.batch_size, 'threads': args.threads, 'warmup': args.warmup,
        'repeats': args.repeats, 'threshold': threshold, 'flip': args.flip, 'modes': modes,
        'speedup_pct': (1 - fast['ms_per_image'] / eager['ms_per_image']) * 100,
        'speedup_factor': eager['ms_per_image'] / fast['ms_per_image'],
        'iou_loss': eager['mean_iou'] - fast['mean_iou'],
    }
    if args.result is not None:
        write_json(args.result, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
