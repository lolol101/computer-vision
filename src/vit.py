import torch
from PIL import Image
from torch import nn
from functools import partial
from collections import OrderedDict


class MLP(nn.Sequential):
    def __init__(self, in_dim, mlp_dim, dropout):
        layers = [
            torch.nn.Linear(in_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, in_dim),
            nn.Dropout(dropout),
        ]
        
        super().__init__(*layers)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Replacing legacy MLPBlock with MLP. See https://github.com/pytorch/vision/pull/6053
        for i in range(2):
            for type in ["weight", "bias"]:
                old_key = f"{prefix}linear_{i+1}.{type}"
                new_key = f"{prefix}{3*i}.{type}"

                if old_key in state_dict:
                    state_dict[new_key] = state_dict.pop(old_key)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        num_heads = 12,
        hidden_dim = 768,
        mlp_dim = 3072,
        dropout = 0.0,
        attention_dropout = 0.0,
        norm_layer = partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        self.num_heads = num_heads

        # Attention block
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=attention_dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

        # MLP block
        self.ln_2 = norm_layer(hidden_dim)
        self.mlp = MLP(hidden_dim, mlp_dim, dropout)

    def forward(self, input):
        x = self.ln_1(input)
        x, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.dropout(x)
        x = x + input

        y = self.ln_2(x)
        y = self.mlp(y)
        y = y + x

        return y
    

class Encoder(nn.Module):
    def __init__(
        self,
        seq_length = 197,
        num_layers = 12,
        num_heads = 12,
        hidden_dim = 768,
        mlp_dim = 3072,
        dropout = 0.0,
        attention_dropout = 0.0,
        norm_layer = partial(nn.LayerNorm, eps=1e-6),
    ):
        super().__init__()
        
        self.pos_embedding = nn.Parameter(torch.empty(1, seq_length, hidden_dim).normal_(std=0.02))  # from BERT
        self.dropout = nn.Dropout(dropout)

        layers = OrderedDict()

        for i in range(num_layers):
            layers[f"encoder_layer_{i}"] = EncoderBlock(
                num_heads,
                hidden_dim,
                mlp_dim,
                dropout,
                attention_dropout,
                norm_layer,
            )

        self.layers = nn.Sequential(layers)
        self.ln = norm_layer(hidden_dim)
    
    def forward(self, x):
        x = x + self.pos_embedding
        x = self.ln(self.layers(self.dropout(x)))
        return x


class VitBase16(nn.Module):
    """Vision Transformer as per https://arxiv.org/abs/2010.11929."""
    def __init__(
        self,
        pretrain_weights = None,
        image_size = 224,
        patch_size = 16,
        num_layers = 12,
        num_heads = 12,
        hidden_dim = 768,
        mlp_dim = 3072,
        dropout = 0.0,
        attention_dropout = 0.0,
        num_classes = 1000
    ):
        super().__init__()

        torch._assert(image_size % patch_size == 0, "Input shape indivisible by patch size!")

        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        
        self.norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.conv_proj = nn.Conv2d(
            in_channels=3, 
            out_channels=hidden_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # Add a class token
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        
        seq_length = (image_size // patch_size) ** 2 + 1

        self.encoder = Encoder(
            seq_length,
            num_layers,
            num_heads,
            hidden_dim,
            mlp_dim,
            dropout,
            attention_dropout,
            self.norm_layer,
        )

        self.heads = nn.Sequential(OrderedDict([
            ("head", nn.Linear(hidden_dim, num_classes)),       
        ]))

        if pretrain_weights is not None:
            state_dict = torch.load(pretrain_weights, map_location="cpu")
            self.load_state_dict(state_dict, strict=True)

    def process_input(self, x):
        n, c, h, w = x.shape
        p = self.patch_size
        n_h = h // p
        n_w = w // p

        # (n, c, h, w) -> (n, hidden_dim, n_h, n_w)
        x = self.conv_proj(x)

        # (n, hidden_dim, n_h, n_w) -> (n, hidden_dim, (n_h * n_w))
        x = x.reshape(n, self.hidden_dim, n_h * n_w)

        # (n, hidden_dim, (n_h * n_w)) -> (n, (n_h * n_w), hidden_dim)
        x = x.permute(0, 2, 1)

        return x
    
    def forward(self, x):
        # Reshape and permute the input tensor
        x = self.process_input(x)
        n = x.shape[0]

        # Expand the class token to the full batch
        batch_class_token = self.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = self.encoder(x)

        # Classifier "token"
        x = x[:, 0]
        x = self.heads(x)

        return x

