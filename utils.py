import json
from pathlib import Path
import random
import numpy as np
import torch
import yaml


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def write_yaml(path, data):
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


class NormalizeImages:
    def __init__(self, device):
        self.device = device
        self.mean = torch.tensor(MEAN, device=device)
        self.std = torch.tensor(STD, device=device)

    def __call__(self, images, channels_last):
        images = torch.as_tensor(images).to(self.device, dtype=torch.float32, non_blocking=True)
        images = (images.div_(255).sub_(self.mean).div_(self.std)).permute(0, 3, 1, 2)
        return images if channels_last else images.contiguous()
