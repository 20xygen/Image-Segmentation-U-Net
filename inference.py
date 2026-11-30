import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from dataset import BirdDataset, collate_images, read_mask
from metrics import binary_iou, logit_threshold, resize_logits
from model import UNet, fuse_batch_norm
from utils import NormalizeImages, get_device, write_json


INFERENCE_MODES = ('eager', 'channels_last', 'fused', 'amp')


def restore_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    model = UNet(config['encoder'], config['decoder_channels']).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint


class Predictor:
    def __init__(self, model, device, mode, flip=False):
        if mode == 'amp' and device.type != 'cuda':
            raise ValueError('AMP inference requires CUDA')
        if mode == 'fused':
            fuse_batch_norm(model)
        self.channels_last = mode != 'eager'
        self.model = model.to(memory_format=torch.channels_last if self.channels_last else torch.contiguous_format)
        self.normalize = NormalizeImages(device)
        self.device = device
        self.amp = mode == 'amp'
        self.flip = flip

    @torch.inference_mode()
    def forward(self, inputs):
        with torch.autocast(self.device.type, enabled=self.amp, dtype=torch.float16):
            logits = self.model(inputs).float()
            if self.flip:
                logits = (logits + self.model(inputs.flip((-1,))).float().flip((-1,))) * 0.5
        return logits

    def __call__(self, images):
        return self.forward(self.normalize(images, self.channels_last)).cpu().numpy()


def run_predictions(predictor, loader, threshold, output_dir=None, scan_thresholds=()):
    cutoff = logit_threshold(threshold)
    scan = {value: logit_threshold(value) for value in scan_thresholds}
    scan_scores = {value: [] for value in scan}
    scores = []
    count = 0
    for images, masks, paths, shapes in loader:
        for logits, mask, path, shape in zip(predictor(images), masks, paths, shapes):
            resized = resize_logits(logits, shape)
            prediction = resized >= cutoff
            if mask is not None:
                scores.append(binary_iou(prediction, mask))
                for value, other_cutoff in scan.items():
                    scan_scores[value].append(binary_iou(resized >= other_cutoff, mask))
            if output_dir is not None:
                output = output_dir / path
                output.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(output)
            count += 1
    result = {'images': count}
    if scores:
        result['mean_iou'] = float(np.mean(scores))
    if scan:
        result['threshold_scan'] = [{'threshold': value, 'mean_iou': float(np.mean(values))} for value, values in scan_scores.items()]
    return result


def score_predictions(dataset, predictions):
    scores = []
    for target, image in zip(dataset.mask_paths, dataset.paths):
        prediction = read_mask(predictions / image.with_suffix('.png'))
        mask = read_mask(target)
        if prediction.shape != mask.shape:
            raise ValueError(f'Prediction and target have different sizes: {image}')
        scores.append(binary_iou(prediction, mask))
    return {'images': len(scores), 'mean_iou': float(np.mean(scores))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--masks', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--mode', choices=INFERENCE_MODES, default='eager')
    parser.add_argument('--image-size', type=int)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--scan-thresholds', type=float, nargs='+', default=[])
    parser.add_argument('--flip', action='store_true')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if args.scan_thresholds and (args.masks is None or args.predictions is not None):
        parser.error('--scan-thresholds requires inference with --masks')
    if args.predictions is not None:
        if args.masks is None:
            parser.error('--predictions requires --masks')
        dataset = BirdDataset(args.images, size=None, masks=args.masks)
        result = score_predictions(dataset, args.predictions)
    else:
        if args.weights is None or (args.masks is None and args.output_dir is None):
            parser.error('Provide --weights and at least one of --masks or --output-dir')
        torch.set_num_threads(args.threads)
        device = get_device(args.device)
        model, checkpoint = restore_model(args.weights, device)
        image_size = checkpoint['config']['image_size'] if args.image_size is None else args.image_size
        dataset = BirdDataset(args.images, image_size, args.masks)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_images)
        threshold = checkpoint['config']['threshold'] if args.threshold is None else args.threshold
        result = run_predictions(Predictor(model, device, args.mode, args.flip), loader, threshold, args.output_dir, args.scan_thresholds)
        result.update({'image_size': image_size, 'threshold': threshold, 'mode': args.mode, 'flip': args.flip})
    if args.result is not None:
        write_json(args.result, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
