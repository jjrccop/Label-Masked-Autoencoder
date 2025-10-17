from torch.utils.data import dataset
from tqdm import tqdm
import os
import random
import argparse
import numpy as np

from torch.utils import data
from util import transforms as T

import torch
import torch.nn as nn

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
from dataloader.voc_dataset import VOCSegmentation
from base_model.LabelMAEv2 import LabelMAE
from util import ext_transform as et

class SegmentationPreset:
    def __init__(self, h_size=224, w_size=224, is_val=False):
        if not is_val:
            trans = [
                et.ExtResize((h_size, w_size)),
                et.ExtToTensor(),
            ]
        else:
            trans = [
                et.ExtResize((h_size, w_size)),
            ]
        self.transforms = et.ExtCompose(trans)

    def __call__(self, img, target):
        return self.transforms(img, target)


def get_transform(base_h=224, base_w=224, is_val=False):
    return SegmentationPreset(base_h, base_w, is_val)

def get_argparser():
    parser = argparse.ArgumentParser()

    # Train Options
    parser.add_argument("--save_val_results_to", default='/root/autodl-tmp/LMAEv2/results',
                        help="save segmentation results to the specified dir")

    parser.add_argument("--crop_val", action='store_true', default=True,
                        help='crop validation (default: False)')
    parser.add_argument("--val_batch_size", type=int, default=4,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--crop-size", default=336, type=int)
    parser.add_argument("--base-size", default=336, type=int)
    parser.add_argument("--patch-size", default=8, type=int)
    parser.add_argument("--mask-ratio", default=0.5, type=float)

    parser.add_argument("--ckpt", default='/root/autodl-tmp/LMAEv2/save_weights/best_voc.pth',
                        type=str, help="resume from checkpoint")
    parser.add_argument("--gpu_id", type=str, default='0',
                        help="GPU ID")
    return parser


def main():
    opts = get_argparser().parse_args()
    opts.num_classes = 21
    decode_fn = VOCSegmentation.decode_target
    dataset = VOCSegmentation(voc_root="/root/autodl-tmp/PascalVOC",
                              mode='val',
                              base_size=opts.base_size,
                              crop_size=opts.crop_size,
                              patch_size=opts.patch_size,
                              mask_ratio=opts.mask_ratio,
                              txt_name="val1.txt")
    val_loader = torch.utils.data.DataLoader(dataset,
                                             batch_size=1,
                                             pin_memory=True,
                                             shuffle=False,
                                             collate_fn=dataset.collate_fn)

    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device: %s" % device)

    # Setup dataloader

    # Set up model (all models are 'constructed at network.modeling)
    model = LabelMAE(num_classes=opts.num_classes,
                     img_size=opts.base_size,
                     patch_size=opts.patch_size,
                     mask_ratio=opts.mask_ratio,
                     device=device)

    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        # https://github.com/VainF/DeepLabV3Plus-Pytorch/issues/8#issuecomment-605601402, @PytaichukBohdan
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model"])
        model = nn.DataParallel(model)
        model.to(device)
        print("Resume model from %s" % opts.ckpt)
        del checkpoint
    else:
        print("[!] Retrain")
        model = nn.DataParallel(model)
        model.to(device)

    # denorm = utils.Denormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # denormalization for ori images

    if opts.save_val_results_to is not None:
        os.makedirs(opts.save_val_results_to, exist_ok=True)
    with torch.no_grad():
        model = model.eval()
        for i, (img, tar, ids_remove, ids_keep) in enumerate(val_loader):
            img = img.to(device)
            tar = tar.to(device)
            ids_remove = ids_remove.to(device)
            ids_keep = ids_keep.to(device)

            pred, _, label_mask = model(img, tar, ids_remove, ids_keep)
            pred = pred.argmax(1)
            pred = pred.cpu().numpy()[0]  # HW
            label_mask = label_mask.cpu().numpy()[0]  # HW
            colorized_preds = decode_fn(pred).astype('uint8')
            colorized_preds = Image.fromarray(colorized_preds)
            colorized_lm = decode_fn(label_mask).astype('uint8')
            colorized_lm = Image.fromarray(colorized_lm)

            # Get Original Image Size
            img_path, mask_path = dataset.get_file_name(i)
            img_PIL = Image.open(img_path)
            mask_PIL = Image.open(mask_path)
            img_w, img_h = img_PIL.size
            transform = get_transform(img_h, img_w, is_val=True)
            basename, _ = os.path.splitext(os.path.basename(img_path))

            # Transform the Output
            colorized_preds, colorized_lm = transform(colorized_preds, colorized_lm)

            print(basename)
            print(img_h, img_w)
            if opts.save_val_results_to:
                img_PIL.save(os.path.join(opts.save_val_results_to, basename + '_img' + '.jpg'))
                mask_PIL.save(os.path.join(opts.save_val_results_to, basename + '_lab' + '.png'))
                colorized_preds.save(os.path.join(opts.save_val_results_to, basename + '_pred' + '.png'))
                colorized_lm.save(os.path.join(opts.save_val_results_to, basename + '_labm' + '.png'))


if __name__ == '__main__':
    main()
