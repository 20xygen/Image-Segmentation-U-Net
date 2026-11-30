from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
FOREGROUND = 255
cv2.setNumThreads(0)


def image_paths(root):
    paths = sorted(path.relative_to(root) for path in root.rglob('*') if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f'No images found in {root}')
    if len({path.with_suffix('') for path in paths}) != len(paths):
        raise ValueError(f'Images with the same relative stem in {root}')
    return paths


def read_rgb(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path):
    with Image.open(path) as image:
        if image.mode in {'P', 'PA'}:
            image = image.convert('RGB')
        mask = np.asarray(image)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return (mask if mask.dtype == np.bool_ else mask == FOREGROUND).astype(np.uint8)


def resize_image(image, size):
    interpolation = cv2.INTER_AREA if max(image.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interpolation)


def augment_pair(image, mask, size, config):
    height, width = mask.shape
    if random.random() < config['zoom_probability']:
        scale = random.uniform(*config['zoom_range'])
        crop_h = max(1, round(height * scale))
        crop_w = max(1, round(width * scale))
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        image = image[top:top + crop_h, left:left + crop_w]
        mask = mask[top:top + crop_h, left:left + crop_w]
    image = resize_image(image, size)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST_EXACT)
    if random.random() < config['horizontal_flip']:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    strength = config['color_jitter']
    if strength:
        contrast = random.uniform(1 - strength, 1 + strength)
        brightness = random.uniform(-strength, strength) * FOREGROUND
        image = cv2.addWeighted(image, contrast, image, 0, brightness)
    return image, mask


class BirdDataset(Dataset):
    def __init__(self, images, size, masks=None, augment=None):
        self.images = Path(images)
        self.size = size
        self.paths = image_paths(self.images)
        self.augment = augment
        self.masks = Path(masks) if masks is not None else None
        if self.masks is not None:
            self.mask_paths = [self.masks / path.with_suffix('.png') for path in self.paths]
            missing = [path for path in self.mask_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(f'Missing {len(missing)} masks, first: {missing[0]}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = read_rgb(self.images / path)
        shape = image.shape[:2]
        mask = read_mask(self.mask_paths[index]) if self.masks is not None else None
        if mask is not None and mask.shape != shape:
            raise ValueError(f'Image and mask have different sizes: {path}: {shape} and {mask.shape}')
        if self.augment is not None:
            return augment_pair(image, mask, self.size, self.augment)
        return resize_image(image, self.size), mask, path.with_suffix('.png'), shape


def collate_images(samples):
    images, masks, paths, shapes = zip(*samples)
    return np.stack(images), masks, paths, shapes
