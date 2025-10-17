import numpy as np
import torch
from torch import nn
import torchinfo
from timm.models.vision_transformer import PatchEmbed, Block
from torch.utils.data import DataLoader

from Extraction.Unet import U_Net
from dataloader.voc_dataset import VOCSegmentation
from util.pos_embed import get_2d_sincos_pos_embed

torch.set_printoptions(threshold=np.inf)


def xor_2d(x, y):
    return torch.stack([x[i, ~torch.isin(x[i, :], y[i, :])]
                        for i in range(x.shape[0])], dim=0)


class LabelMAEBlock(nn.Module):
    def __init__(self, img_size=480, in_chans=3, patch_size=16, num_classes=21,  # General Parameter
                 encoder_embed_dim=1440, encoder_depth=12, encoder_num_heads=16,  # Encoder Specifics
                 decoder_embed_dim=720, decoder_depth=8, decoder_num_heads=16,  # Decoder Specifics
                 mlp_ratio=4., norm_layer=nn.LayerNorm, unet_dim=64):
        super().__init__()

        # General Parameter Initialize
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_classes = num_classes
        self.num_patches = self.grid_size ** 2
        self.encoder_embed_dim = encoder_embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.unet_dim = unet_dim

        # Vision-Transformer Classification Token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_embed_dim))

        # LabelMAE Encoder Specifics
        self.encoder_patch_embed = PatchEmbed(img_size=img_size, patch_size=self.patch_size,
                                              in_chans=in_chans + self.num_classes,
                                              embed_dim=encoder_embed_dim)
        self.encoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, encoder_embed_dim),
                                              requires_grad=False)
        self.encoder_blocks = nn.ModuleList([
            Block(encoder_embed_dim, encoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(encoder_depth)])
        self.encoder_norm = norm_layer(encoder_embed_dim)

        # LabelMAE Decoder Specifics
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.decoder_patch_embed = PatchEmbed(img_size, self.patch_size, 3, decoder_embed_dim)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim),
                                              requires_grad=False)
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)

        # Decoder Block to Patch
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_size ** 2 * self.num_classes, bias=True)

        # Other Things
        self.fuse_conv = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=1, stride=1)
        self.relu = nn.ReLU()
        self.img_down_sampling = U_Net(in_channels=in_chans, out_channels=in_chans * 2)
        self.label_extract = nn.Conv2d(in_channels=self.num_classes, out_channels=self.num_classes, kernel_size=1, stride=1)

        # Parameter Initialize
        self.initialize_weights()

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        encoder_pos_embed = get_2d_sincos_pos_embed(self.encoder_pos_embed.shape[-1], self.grid_size,
                                                    cls_token=True)
        self.encoder_pos_embed.data.copy_(torch.from_numpy(encoder_pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.grid_size,
                                                    cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.encoder_patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        # torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def encoder(self, fuse, ids_keep):
        # embed patches
        fuse_patch = self.encoder_patch_embed(fuse)
        fuse_patch = fuse_patch + self.encoder_pos_embed[:, 1:, :]

        # Random Masking
        fuse_patch = torch.gather(fuse_patch, dim=1, index=ids_keep.unsqueeze(-1).
                                  repeat(1, 1, self.encoder_embed_dim).to(torch.int64))

        # append cls token
        cls_token = self.cls_token + self.encoder_pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(fuse_patch.shape[0], -1, -1)
        x = torch.cat((cls_tokens, fuse_patch), dim=1)

        # apply Transformer blocks
        for blk in self.encoder_blocks:
            x = blk(x)
        x = self.encoder_norm(x)

        return x

    def decoder(self, x, img, ids_restore, ids_remove):
        # embed tokens
        x = self.decoder_embed(x)
        img_patch = self.decoder_patch_embed(img)

        # Image Residual Connection
        img_comp = torch.gather(img_patch, dim=1, index=ids_remove.unsqueeze(-1).repeat(1, 1, self.decoder_embed_dim)
                                .to(torch.int64))
        x_ = torch.cat([x[:, 1:, :], img_comp], dim=1)

        # Unshuffle & Append cls token & Add Pos Embed
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]).to(torch.int64))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def unpatchify(self, x, dim):
        """
        x: (N, L, patch_size**2 * unet_dim)
        imgs: (N, unet_dim, H, W)
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, dim))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], dim, h * p, h * p))
        return imgs

    def stack_fuse(self, img, label):
        fuse_stack = torch.cat([img, label], dim=1)
        return fuse_stack

    def stack_fuse_with_down_sampling(self, img, label):
        img = self.img_down_sampling(img)
        # print("Img shape:", img.shape)
        fuse_stack = torch.cat([img, label], dim=1)
        return fuse_stack

    def label_expand(self, label):
        label = torch.stack([(label == i).to(torch.float) for i in range(self.num_classes)], dim=1)
        label = self.label_extract(label)
        return label

    def forward(self, img, label, ids_keep, ids_restore, ids_remove):
        label = self.label_expand(label)
        fuse = self.stack_fuse(img, label)
        # fuse = self.stack_fuse_with_down_sampling(img, label)
        print(fuse.shape)
        x = self.encoder(fuse, ids_keep)
        x = self.decoder(x, img, ids_restore, ids_remove)
        x = self.unpatchify(x, self.num_classes)
        out = self.relu(x)

        return out


class LabelMAE(nn.Module):
    def __init__(self, img_size=128, in_chans=3, patch_size=8, num_classes=2,
                 mask_ratio=0.6, encoder_embed_dim=1440, decoder_embed_dim=720,
                 encoder_block=12, decoder_block=8, device='cuda'):
        super(LabelMAE, self).__init__()
        # assert (mask_ratio * 100) % depth == 0, 'Mask Ratio doesn't match Depth'
        assert img_size % patch_size == 0, 'Image Size can not divided by Grid Size.'

        # General Parameters
        self.device = device
        self.img_size = img_size
        self.in_chans = in_chans
        self.grid_size = img_size // patch_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.num_patches = self.grid_size ** 2
        self.mask_ratio = mask_ratio

        # LabelMAE Blocks
        self.label_mae_block = LabelMAEBlock(img_size=img_size, in_chans=in_chans, patch_size=patch_size,
                                             num_classes=num_classes,
                                             encoder_embed_dim=encoder_embed_dim, decoder_embed_dim=decoder_embed_dim,
                                             encoder_depth=encoder_block, decoder_depth=decoder_block)

    def patchify(self, label):
        """
        label: (N, 1, H, W)
        x: (N, L, patch_size**2)
        """
        p = self.patch_size
        label = torch.unsqueeze(label, dim=1)
        assert label.shape[2] == label.shape[3] and label.shape[2] % p == 0

        h = w = label.shape[2] // p
        x = label.reshape(shape=(label.shape[0], 1, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(label.shape[0], h * w, p ** 2))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2)
        label: (N, 1, H, W)
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 1))
        x = torch.einsum('nhwpqc->nchpwq', x)
        label = x.reshape(shape=(x.shape[0], 1, h * p, h * p))
        label = torch.squeeze(label, dim=1)
        return label

    def label_joint(self, label, pred_label, masked_patches):
        label_patch = self.patchify(label)
        pred_label_patch = self.patchify(pred_label)

        rest_patches = torch.arange(0, self.num_patches, device=self.device).expand(label.shape[0], self.num_patches)
        rest_patches = xor_2d(rest_patches, masked_patches)
        ids_class = torch.cat((rest_patches, masked_patches), dim=1)
        ids_restore = torch.argsort(ids_class, dim=1)

        label_patch = torch.gather(label_patch, dim=1, index=ids_class.unsqueeze(-1).repeat(1, 1, self.patch_size ** 2).
                                   to(torch.int64))[:, :rest_patches.shape[1]]
        pred_label_patch = torch.gather(pred_label_patch, dim=1,
                                        index=ids_class.unsqueeze(-1).repeat(1, 1, self.patch_size ** 2).
                                        to(torch.int64))[:, rest_patches.shape[1]:]
        joint_label = torch.cat((label_patch, pred_label_patch), dim=1)
        joint_label = torch.gather(joint_label, dim=1,
                                   index=ids_restore.unsqueeze(-1).repeat(1, 1, self.patch_size ** 2).
                                   to(torch.int64))

        joint_label = self.unpatchify(joint_label)

        return joint_label

    def expand_mask(self, mask):
        mask = mask.unsqueeze(2)
        mask = mask.expand(mask.shape[0], self.num_patches, self.patch_size)
        mask = mask.reshape(mask.shape[0], self.grid_size, self.grid_size * self.patch_size)
        mask = mask.repeat(1, 1, self.patch_size)
        mask = torch.reshape(mask, (mask.shape[0], self.img_size, self.img_size))
        return mask

    def gen_mask(self, x, ids_remove, ids_keep):
        # Get Batch and Patches info
        N = x.shape[0]
        L = self.num_patches

        # Calcu the Length to keep
        len_keep = int(L * (1 - self.mask_ratio))

        # Get Restore Index
        ids_restore = torch.cat([ids_keep, ids_remove], dim=1)
        ids_restore = torch.argsort(ids_restore, dim=1)

        # Get Mask
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return ids_restore, mask

    def forward(self, img, label, ids_remove, ids_keep):
        ids_restore, mask = self.gen_mask(img, ids_remove, ids_keep)
        mask = self.expand_mask(mask)
        mask_index = (mask == 1)
        label_mask = label.clone()
        label_mask[mask_index] = 0.0
        x = self.label_mae_block(img, label_mask, ids_keep, ids_restore, ids_remove)

        return x, mask.flatten(1), label_mask


if __name__ == '__main__':
    # train_dataset = VOCSegmentation(voc_root='/home/jjerry/cx_DATA/PascalVOC', txt_name="train1.txt")
    # train_loader = DataLoader(dataset=train_dataset, batch_size=8, shuffle=False, pin_memory=True,
    #                           collate_fn=VOCSegmentation.collate_fn)
    # num_batches = len(train_loader)
    # net = LabelMAE()
    # cnt = 0
    # for data, label in train_loader:
    #     print(data.shape, label.shape)
    #     output = net(data, label)
    #     print(output.shape)
    #     if cnt > 5:
    #         break
    #     cnt = cnt + 1
    model = LabelMAE(num_classes=21,
                     img_size=224,
                     patch_size=8,
                     mask_ratio=0.5)
    torchinfo.summary(model, input_size=[(4, 3, 224, 224), (4, 224, 224), (4, 392), (4, 392)], depth=3)
