import torch
import torch.nn as nn
import torch.nn.functional as F
import math

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        residual = x
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).view(1, 1, seq_len, seq_len)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.layer_norm(residual + self.out_proj(context))

class HybridMambaAttentionBlock(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, num_heads=4, dropout=0.1):
        super().__init__()
        if HAS_MAMBA:
            self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=4, expand=expand)
        else:
            self.mamba = nn.GRU(d_model, d_model, batch_first=True)
        self.mamba_norm = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        mamba_out = self.mamba(x) if HAS_MAMBA else self.mamba(x)[0]
        x = self.mamba_norm(x + self.dropout(mamba_out))
        return self.attn(x)

class PathMambaModel(nn.Module):
    def __init__(self, input_dim=4, d_model=128, n_layers=3, d_state=16, num_heads=4):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.layers = nn.ModuleList([HybridMambaAttentionBlock(d_model, d_state=d_state, expand=2, num_heads=num_heads) for _ in range(n_layers)])
        self.score_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def forward(self, path_features):
        x = self.input_proj(path_features)
        for layer in self.layers: x = layer(x)
        return self.score_head(x[:, -1, :]).squeeze(-1)
