import numpy as np
import torch
import torchinfo
from torch import nn
from timm.models.vision_transformer import PatchEmbed, Block
from torch.utils.data import DataLoader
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
        self.fuse_conv = nn.Conv2d(in_channels=3, out_channels=3+self.num_classes, kernel_size=1, stride=1)
        self.relu = nn.ReLU()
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

    def encoder(self, fuse):
        # embed patches
        fuse_patch = self.encoder_patch_embed(fuse)
        fuse_patch = fuse_patch + self.encoder_pos_embed[:, 1:, :]

        # append cls token
        cls_token = self.cls_token + self.encoder_pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(fuse_patch.shape[0], -1, -1)
        x = torch.cat((cls_tokens, fuse_patch), dim=1)

        # apply Transformer blocks
        for blk in self.encoder_blocks:
            x = blk(x)
        x = self.encoder_norm(x)

        return x

    def decoder(self, x):
        # embed tokens
        x = self.decoder_embed(x)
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

    def forward(self, img):
        fuse = self.fuse_conv(img)
        x = self.encoder(fuse)
        x = self.decoder(x)
        x = self.unpatchify(x, self.num_classes)
        out = self.relu(x)

        return out


class LabelMAE_pretrain(nn.Module):
    def __init__(self, img_size=224, in_chans=3, patch_size=8, num_classes=21,
                 mask_ratio=1, encoder_embed_dim=1440, decoder_embed_dim=720,
                 encoder_block=12, decoder_block=8, device='cuda'):
        super(LabelMAE_pretrain, self).__init__()
        # assert (mask_ratio * 100) % depth == 0, 'Mask Ratio doesn't match Depth'
        assert img_size % patch_size == 0, 'Image Size can not divided by Grid Size.'
        assert mask_ratio == 1, 'Mask Ratio is not equal to 1'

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

    def forward(self, img):
        x = self.label_mae_block(img)

        return x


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
                     mask_ratio=1)
    torchinfo.summary(model, input_size=[(4, 3, 224, 224)], depth=3)
