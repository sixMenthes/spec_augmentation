import copy
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
import angular_loss

"""
Module definition for position embedding as decribed in Attention Is All You Need by Vaswani et al (2017)

Code is based on the publically available code for Tokens-to-Token ViT: Training Vision Transformers from Scratch on ImageNet by Yuan et al (2021)

Code here is identical to the code in Position Embeddings for Vision Transformers, Explained
"""

####################################
## Packages
####################################



####################################
## Position Embedding
####################################
def get_sinusoid_encoding(num_tokens, token_len):
    """ Make Sinusoid Encoding Table

        Args:
            num_tokens (int): number of tokens
            token_len (int): length of a token

        Returns:
            (torch.FloatTensor) sinusoidal position encoding table
    """

    def get_position_angle_vec(i):
        return [i / np.power(10000, 2 * (j // 2) / token_len) for j in range(token_len)]

    sinusoid_table = np.array([get_position_angle_vec(i) for i in range(num_tokens)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


def img_to_patch(x, patch_h, patch_w, flatten_channels=True):
    """
    Inputs:
        x - Tensor representing the image of shape [B, C, H, W]
        patch_size - Number of pixels per dimension of the patches (integer)
        flatten_channels - If True, the patches will be returned in a flattened format
                           as a feature vector instead of a image grid.
    """
    if len(x.shape) != 4:
        raise ValueError(f"Expected 4D tensor [B, C, H, W], got {x.shape}")

    B, C, H, W = x.shape # [B, C, H, W], MNIST [B, 1, 28, 28]

    if H % patch_h != 0 or W % patch_w != 0:
        raise ValueError(f"patch_h={patch_h} or patch_w={patch_w} do not divide H={H} or W={W} evenly.")

    x = x.reshape(B, C, H // patch_h, patch_h, W // patch_w, patch_w) # [B, C, H', p_H, W', p_W], MNIST [B, 1, 4, 7, 4, 7]
    x = x.permute(0, 2, 4, 1, 3, 5)  # [B, H', W', C, p_H, p_W], MNIST [B, 4, 4, 1, 7, 7]
    x = x.flatten(1, 2)  # [B, H'*W', C, p_H, p_W], MNIST [B, 16, 1, 7, 7]
    if flatten_channels:
        x = x.flatten(2, 4)  # [B, H'*W', C*p_H*p_W], MNIST [B, 16, 49]

    print(f"patch dimensions = {x.shape}")
    return x


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_heads, block_id, patch_size, h, w, dropout=0.0):
        """
        Inputs:
            embed_dim - Dimensionality of input and attention feature vectors
            hidden_dim - Dimensionality of hidden layer in feed-forward network
                         (usually 2-4x larger than embed_dim)
            num_heads - Number of heads to use in the Multi-Head Attention block
            dropout - Amount of dropout to apply in the feed-forward network
        """
        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.layer_norm_2 = nn.LayerNorm(embed_dim)
        self.linear = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.block_id = block_id
        self.patch_size = patch_size
        self.h = h
        self.w = w

    def forward(self, x):
        inp_x = self.layer_norm_1(x)
        x = x + self.attn(inp_x, inp_x, inp_x)[0]
        x = x + self.linear(self.layer_norm_2(x))
        return x


class Expert(nn.Module):

    def __init__(self, embed_dim, num_keep=50):
        super(Expert, self).__init__()
        self.num_keep = num_keep
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.fc2 = nn.Linear(embed_dim, embed_dim//2)
        self.fc3 = nn.Linear(embed_dim//2, 1)

    def forward(self, input):
        # Fully connected layer F5: (N, 400) Tensor input,
        # and outputs a (N, 120) Tensor, it uses RELU activation function
        f5 = F.relu(self.fc1(input))
        # Fully connected layer F6: (N, 120) Tensor input,
        # and outputs a (N, 84) Tensor, it uses RELU activation function
        f6 = F.relu(self.fc2(f5))
        # Gaussian layer OUTPUT: (N, 84) Tensor input, and
        # outputs a (N, 10) Tensor
        output = self.fc3(f6)

        _, indices = torch.sort(output, descending=True, dim=1)

        best_k = indices[:, 0: self.num_keep, :].squeeze(2)
        ioji = best_k.detach().cpu().numpy()
        ughg = input.detach().cpu().numpy()
        iojijji = output.detach().cpu().numpy()
        best_k += 1  #account for cls token

        return best_k

    def remove_useless(self, input, best_k):
        keeps = torch.zeros((input.size()[0], (self.num_keep * 2) + 1, input.size()[2])).to("cuda")
        for e in range(input.size()[0]):
            keeps[e, 1:] = input[e, best_k[e, :]]
            keeps[e, 0] = input[e, 0]
        return keeps


class VisionTransformer(nn.Module):
    def __init__(
        self,
        embed_dim,
        hidden_dim,
        num_channels,
        num_heads,
        num_layers,
        num_classes,
        img_dim,
        num_patches,
        dropout=0.0,
        aam=False
    ):
        """
        Inputs:
            embed_dim - Dimensionality of the input feature vectors to the Transformer
            hidden_dim - Dimensionality of the hidden layer in the feed-forward networks
                         within the Transformer
            num_channels - Number of channels of the input (3 for RGB or 1 for grayscale)
            num_heads - Number of heads to use in the Multi-Head Attention block
            num_layers - Number of layers to use in the Transformer
            num_classes - Number of classes to predict
            patch_size - Number of pixels that the patches have per dimension
            num_patches - Maximum number of patches an image can have
            dropout - Amount of dropout to apply in the feed-forward network and
                      on the input encoding
        """
        super().__init__()
        self.is_aam = aam

        # Layers/Networks 
        self.input_layer_td = nn.Linear(num_channels * img_dim, embed_dim)
        self.input_layer_fd = nn.Linear(num_channels * img_dim, embed_dim)

        self.transformer = nn.Sequential(
            *(AttentionBlock(embed_dim, hidden_dim, num_heads, _, img_dim, 28, 56, dropout=dropout) for _ in range(num_layers))
        )
        self.layerNorm = nn.LayerNorm(embed_dim)
        self.mlp_head = nn.Linear(embed_dim, num_classes, bias=False)
        if not aam:
            self.mlp_head = nn.Linear(embed_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

        # Parameters/Embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.pos_embedding = nn.Parameter(data=get_sinusoid_encoding(num_tokens=int((num_patches * 2) + 1), token_len=int(embed_dim)), requires_grad=False)
        self.metric_fc = angular_loss.ArcFace().to("cuda")
        self.return_embeddings = False

    def forward(self, x):
        # Preprocess input
        td_patches = img_to_patch(x, x.size()[2], 1)  # x.shape ---> batch, num_patches, (patch_size**2)
        fd_patches = img_to_patch(x, 1, x.size()[3])  # x.shape ---> batch, num_patches, (patch_size**2)

        td_embeddings = self.input_layer_td(td_patches)  # x.shape ---> batch, num_patches, embed_dim
        fd_embeddings = self.input_layer_fd(fd_patches)  # x.shape ---> batch, num_patches, embed_dim
        x = torch.cat((td_embeddings, fd_embeddings), 1)
        print(f"x = td_embedding concat fd embedding, shape = {x.shape}")

        B, T, _ = x.shape

        # Add CLS token and positional encoding
        cls_token = self.cls_token.repeat(B, 1, 1)
        print(f"cls_token shape = {cls_token.shape}")
        x = torch.cat([cls_token, x], dim=1)  # x.shape ---> batch, num_patches+1, embed_dim
        print(f"x = cls_token concat x, shape = {x.shape}")
        print(f"positional embedding = {self.pos_embedding.shape}")
        x = x + self.pos_embedding  # x.shape ---> batch, num_patches+1, embed_dim

        # Apply Transformer
        x = self.dropout(x)
        x = x.transpose(0, 1)  # x.shape ---> num_patches+1, batch, embed_dim
        x = self.transformer(x)  # x.shape ---> num_patches+1, batch, embed_dim

        # Perform classification prediction
        cls = x[0]

        if self.return_embeddings:
            return cls

        norm_cls = self.layerNorm(cls)

        if self.is_aam:

            w = None

            for W in self.mlp_head.parameters():
                w = F.normalize(W, p=2, dim=1)

            out = F.linear(F.normalize(norm_cls, p=2, dim=1), w)

            return out

        out = self.mlp_head(norm_cls)

        return out

