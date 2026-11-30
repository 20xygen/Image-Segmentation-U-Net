import argparse
import math
from pathlib import Path
import platform
from time import perf_counter
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataset import BirdDataset, collate_images
from inference import Predictor, run_predictions
from metrics import segmentation_loss
from model import UNet
from utils import NormalizeImages, get_device, read_config, save_checkpoint, seed_everything, write_json, write_yaml


def train_epoch(model, loader, optimizer, scaler, normalize, config, device, epoch):
    model.train()
    total_loss = torch.zeros((), device=device)
    samples = 0
    start = perf_counter()
    for step, (images, masks) in enumerate(loader, 1):
        images = normalize(images, config['channels_last'])
        masks = masks.to(device, dtype=torch.float32, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled(), dtype=torch.float16):
            loss = segmentation_loss(model(images), masks, config['dice_weight'])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(images)
        samples += len(images)
        if step == 1 or step % config['log_every'] == 0 or step == len(loader):
            average = total_loss.item() / samples
            if not math.isfinite(average):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}, step {step}')
            print(f'Epoch {epoch:02d} | step {step:03d}/{len(loader)} | loss {average:.4f} | {perf_counter() - start:.1f}s', flush=True)
    return total_loss.item() / samples


def lr_multiplier(epoch, epochs, warmup_epochs, min_ratio):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
    return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2


def train(config, data_root, run_dir, device, resume):
    last_path = run_dir / 'last.pt'
    if last_path.exists() and not resume:
        raise FileExistsError(f'{last_path} already exists. Use --resume or another runs directory.')
    previous = torch.load(last_path, map_location='cpu', weights_only=True) if resume else None
    if previous is not None and previous['config'] != config:
        raise ValueError('The resume configuration must match the saved configuration')
    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(run_dir / 'config.yaml', config)
    seed_everything(config['seed'])
    torch.set_num_threads(config['threads'])
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = config['cudnn_benchmark']
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor()
    write_json(run_dir / 'environment.json', {'device': str(device), 'hardware': hardware, 'torch': str(torch.__version__), 'python': platform.python_version()})
    model = UNet(config['encoder'], config['decoder_channels'], pretrained=config['pretrained'] and previous is None)
    memory_format = torch.channels_last if config['channels_last'] else torch.contiguous_format
    model = model.to(device, memory_format=memory_format)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': config['encoder_lr']},
        {'params': [*model.decoder.parameters(), *model.head.parameters()], 'lr': config['decoder_lr']},
    ], weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'] and device.type == 'cuda')
    history = []
    if previous is not None:
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        scaler.load_state_dict(previous['scaler'])
        history = previous['history']
        write_json(run_dir / 'history.json', history)
    best_iou = max((row['val_iou'] for row in history), default=-1.0)

    size = config['image_size']
    train_set = BirdDataset(data_root / 'train' / 'images', size, data_root / 'train' / 'gt', config['augment'])
    val_set = BirdDataset(data_root / 'val' / 'images', size, data_root / 'val' / 'gt')
    generator = torch.Generator()
    train_loader = DataLoader(train_set, batch_size=config['batch_size'], shuffle=True, num_workers=config['workers'], pin_memory=device.type == 'cuda', generator=generator)
    val_loader = DataLoader(val_set, batch_size=config['batch_size'], num_workers=config['workers'], collate_fn=collate_images)
    normalize = NormalizeImages(device)
    predictor = Predictor(model, device, 'channels_last' if config['channels_last'] else 'eager')
    print(f'{config["name"]} | {hardware} | train={len(train_set)} | val={len(val_set)}', flush=True)

    with SummaryWriter(log_dir=run_dir / 'tensorboard', purge_step=len(history) + 1 if previous is not None else None) as writer:
        for epoch in range(len(history), config['epochs']):
            start = perf_counter()
            seed_everything(config['seed'] + epoch)
            generator.manual_seed(config['seed'] + epoch)
            factor = lr_multiplier(epoch, config['epochs'], config['warmup_epochs'], config['min_lr_ratio'])
            for group, name in zip(optimizer.param_groups, ('encoder_lr', 'decoder_lr')):
                group['lr'] = config[name] * factor
            loss = train_epoch(model, train_loader, optimizer, scaler, normalize, config, device, epoch + 1)
            model.eval()
            val = run_predictions(predictor, val_loader, config['threshold'])
            iou = val['mean_iou']
            row = {'epoch': epoch + 1, 'train_loss': loss, 'val_iou': iou, 'seconds': perf_counter() - start}
            history.append(row)
            checkpoint = {'model': model.state_dict(), 'config': config, **row}
            if iou > best_iou:
                best_iou = iou
                save_checkpoint(run_dir / 'best.pt', checkpoint)
            save_checkpoint(last_path, {**checkpoint, 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'history': history})
            write_json(run_dir / 'history.json', history)
            writer.add_scalar('loss/train', loss, epoch + 1)
            writer.add_scalar('iou/val', iou, epoch + 1)
            writer.add_scalar('lr/encoder', optimizer.param_groups[0]['lr'], epoch + 1)
            writer.add_scalar('lr/decoder', optimizer.param_groups[1]['lr'], epoch + 1)
            writer.flush()
            print(f'Epoch {epoch + 1:02d} | train loss {loss:.4f} | val IoU {iou:.5f} | best {best_iou:.5f} | {row["seconds"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read_config(args.config)
    train(config, args.data_root, args.runs_dir / config['name'], get_device(args.device), args.resume)


if __name__ == '__main__':
    main()
