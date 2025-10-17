from random import random

import math
import torch
from torch.utils.data import Dataset
import os
from PIL import Image
from torchvision import transforms
import numpy as np
from util import transforms as T
from torchvision.transforms import functional as F

torch.set_printoptions(sci_mode=False)


class SegmentationPreset:
    def __init__(self, base_size=224, crop_size=448, mode='train'):
        if mode == 'train':
            trans = [
                T.RandomCrop(crop_size),
                T.Resize(base_size),
                T.ToTensor(),
            ]
        else:
            trans = [
                T.Resize(base_size),
                T.ToTensor(),
            ]
        self.transforms = T.Compose(trans)

    def __call__(self, img, target):
        return self.transforms(img, target)


def cut_and_totensor(list, len_remove):
    idx = torch.randperm(len(list))
    res_remove = torch.tensor(list)[idx[:len_remove]]
    res_keep = torch.tensor(list)[idx[len_remove:]]
    return res_remove, res_keep


def voc_cmap(N=256, normalized=False):
    def bitget(byteval, idx):
        return (byteval & (1 << idx)) != 0

    dtype = 'float32' if normalized else 'uint8'
    cmap = np.zeros((N, 3), dtype=dtype)
    for i in range(N):
        r = g = b = 0
        c = i
        for j in range(8):
            r = r | (bitget(c, 0) << 7 - j)
            g = g | (bitget(c, 1) << 7 - j)
            b = b | (bitget(c, 2) << 7 - j)
            c = c >> 3

        cmap[i] = np.array([r, g, b])

    cmap = cmap / 255 if normalized else cmap
    return cmap


class VOCSegmentation(Dataset):
    cmap = voc_cmap()

    def __init__(self, voc_root="~/autodl-tmp", txt_name: str = "train.txt", mode='train', base_size=224, crop_size=224,
                 patch_size=8, mask_ratio=0.2):
        super(VOCSegmentation, self).__init__()
        self.mean = [0.41134562, 0.39008571, 0.35723495]
        self.std = [0.22428364, 0.21923417, 0.21675185]
        self.txt_name = txt_name

        root = os.path.join(voc_root, "VOC2012")
        assert os.path.exists(root), "path '{}' does not exist.".format(root)
        image_dir = os.path.join(root, 'JPEGImages')
        mask_dir = os.path.join(root, 'SegmentationClass')

        txt_path = os.path.join(root, "ImageSets", "Segmentation", txt_name)
        assert os.path.exists(txt_path), "file '{}' does not exist.".format(txt_path)
        with open(os.path.join(txt_path), "r") as f:
            file_names = [x.strip() for x in f.readlines() if len(x.strip()) > 0]

        self.images = [os.path.join(image_dir, x + ".jpg") for x in file_names]
        self.masks = [os.path.join(mask_dir, x + ".png") for x in file_names]
        assert (len(self.images) == len(self.masks))

        self.mask_ratio = mask_ratio
        self.base_size = base_size
        self.crop_size = crop_size
        self.patch_size = patch_size
        assert base_size % patch_size == 0, "base_size can not divided by patch_size"
        self.grid_size = base_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.transforms = SegmentationPreset(base_size, crop_size, mode)

        self.mask_func1 = self.get_patches_by_random
        self.mask_func2 = self.get_patches_by_background
        self.mask_func3 = self.get_patches_by_high_label_ratio

    def get_patches_by_high_label_ratio(self, target, mask_ratio):
        ids_back = []
        ids_label = []
        ratio = random()
        for i in range(self.num_patches):
            x = i // self.grid_size * self.patch_size
            y = i % self.grid_size * self.patch_size
            patch_cls = torch.bincount(target[x:x + self.patch_size, y:y + self.patch_size].flatten(), minlength=256)
            back_ratio = (patch_cls[0] + patch_cls[255]) / (self.patch_size ** 2)
            if back_ratio == 1.0:
                ids_back.append(i)
            else:
                ids_label.append(i)
        len_remove = int(self.num_patches * mask_ratio)
        if len(ids_back) < len_remove - int(len_remove * ratio):
            ids_remove, ids_keep = cut_and_totensor(ids_label, len_remove)
            b_ids_remove, b_ids_keep = cut_and_totensor(ids_back, 0)
        elif len(ids_label) >= int(len_remove * ratio):
            ids_remove, ids_keep = cut_and_totensor(ids_label, int(len_remove * ratio))
            b_ids_remove, b_ids_keep = cut_and_totensor(ids_back, len_remove - int(len_remove * ratio))
        else:
            ids_remove, ids_keep = cut_and_totensor(ids_label, len(ids_label))
            b_ids_remove, b_ids_keep = cut_and_totensor(ids_back, len_remove - len(ids_label))
        ids_keep = torch.cat([ids_keep, b_ids_keep], dim=0)
        ids_remove = torch.cat([ids_remove, b_ids_remove], dim=0)
        return ids_remove, ids_keep

    def get_patches_by_background(self, target, mask_ratio):
        ids_back = []
        ids_label = []
        for i in range(self.num_patches):
            x = i // self.grid_size * self.patch_size
            y = i % self.grid_size * self.patch_size
            patch_cls = torch.bincount(target[x:x + self.patch_size, y:y + self.patch_size].flatten(), minlength=256)
            back_ratio = (patch_cls[0] + patch_cls[255]) / (self.patch_size ** 2)
            if back_ratio == 0.0:
                ids_label.append(i)
            else:
                ids_back.append(i)
        len_remove = int(self.num_patches * mask_ratio)
        if len(ids_back) < len_remove:
            ids_remove, ids_keep = cut_and_totensor(ids_label, len_remove - len(ids_back))
            b_ids_remove, b_ids_keep = cut_and_totensor(ids_back, len(ids_back))
        else:
            ids_remove, ids_keep = cut_and_totensor(ids_label, 0)
            b_ids_remove, b_ids_keep = cut_and_totensor(ids_back, len_remove)
        ids_keep = torch.cat([ids_keep, b_ids_keep], dim=0)
        ids_remove = torch.cat([ids_remove, b_ids_remove], dim=0)
        return ids_remove, ids_keep

    def get_patches_by_random(self, target, mask_ratio):
        len_keep = int(self.num_patches * (1 - mask_ratio))
        noise = torch.rand(self.num_patches)
        ids_mask = torch.argsort(noise)
        ids_keep = ids_mask[:len_keep]
        ids_remove = ids_mask[len_keep:]
        return ids_remove, ids_keep

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is the image segmentation.
        """
        img = Image.open(self.images[index]).convert('RGB')
        target = Image.open(self.masks[index])
        img, target = self.transforms(img, target)
        target[target == 255] = 0
        # ids_remove, ids_keep = self.mask_func(target, self.mask_ratio)
        r = random()
        if r >= 0.2:
            ids_remove, ids_keep = self.mask_func1(target, self.mask_ratio)
        elif 0.2 < r <= 0.6:
            ids_remove, ids_keep = self.mask_func2(target, self.mask_ratio)
        else:
            ids_remove, ids_keep = self.mask_func3(target, self.mask_ratio)
        return img, target, ids_remove, ids_keep

    def get_file_name(self, index):
        return self.images[index], self.masks[index]

    def __len__(self):
        return len(self.images)

    @staticmethod
    def collate_fn(batch):
        images, targets, ids_remove, ids_keep = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        ids_remove = torch.tensor(np.array([item.numpy() for item in ids_remove]))
        ids_keep = torch.tensor(np.array([item.numpy() for item in ids_keep]))
        return batched_imgs, batched_targets, ids_remove, ids_keep

    @classmethod
    def decode_target(cls, mask):
        """decode semantic mask to RGB image"""
        return cls.cmap[mask]


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


if __name__ == '__main__':
    #     dataset = VOCSegmentation(voc_root="/root/autodl-tmp/PascalVOC", test_mode=True)
    #     val_loader = torch.utils.data.DataLoader(dataset,
    #                                              batch_size=1,
    #                                              pin_memory=True,
    #                                              shuffle=False,
    #                                              collate_fn=dataset.collate_fn)
    #     # csum = torch.zeros(size=[256])
    #     # print(csum.shape)
    #     #
    #     # unloader = transforms.ToPILImage()
    #     # cnt = 0
    #     # max_class_num = -1
    #     # file_name = ""
    #     csum = torch.zeros(size=[256])
    #     for i, (img, tar, _, _) in enumerate(val_loader):
    #         csum = csum + torch.bincount(tar.flatten(), minlength=256)
    #
    #     print(csum.shape)
    #     print(csum)
    #     # min_vals, _ = torch.min(x, dim=1, keepdim=True)
    #     # max_vals, _ = torch.max(x, dim=1, keepdim=True)
    #     # scaled_x = (x - min_vals) / (max_vals - min_vals)
    #     # norm = torch.nn.Sigmoid()
    #     # x = 1.0 - norm(scaled_x)
    #     print(x)
    # # 187458064,   3521938,   1035646,   3637831,   2620099,   2100111,
    # #   7518235,   6269593,  11081160,   3583617,   3145413,   4138348,
    # #   7151123,   3823818,   4877909,  17887088,   2793712,   3858788,
    # #   5337749,   6258319,   3676635,
    #
    # # 186598128,   3765211,   1270822,   4090557,   2731919,   2413266,
    # #   7880113,   5505114,  10446721,   3394416,   3737020,   4097587,
    # #   7610855,   4434464,   5238878,  18201692,   2442510,   3815994,
    # #   4459535,   6377364,   3295284,
    for i in range(100):
        print(random())
