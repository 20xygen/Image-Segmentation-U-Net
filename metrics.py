import math
import cv2
import numpy as np
import torch
from torch.nn import functional as F


def segmentation_loss(logits, masks, dice_weight):
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probabilities = logits.float().sigmoid()
    intersection = (probabilities * masks).sum(dim=(1, 2))
    total = (probabilities + masks).sum(dim=(1, 2))
    dice = (2 * intersection + 1) / (total + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - dice.mean())


def resize_logits(logits, shape):
    return cv2.resize(logits, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def logit_threshold(threshold):
    if not 0 < threshold < 1:
        raise ValueError('Threshold must be between 0 and 1')
    return math.log(threshold / (1 - threshold))


def binary_iou(prediction, target):
    intersection = np.count_nonzero(prediction & target)
    union = np.count_nonzero(prediction | target)
    return intersection / union if union else 1.0
