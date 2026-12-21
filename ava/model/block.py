from torch import nn
from .attention import Attention
from .moe import MoE, SwiGLU
from .norm import RMSNorm

class Block(nn.Module):
  def __init__(self, cfg, layer_idx):
    super().__init__()
    self.is_dense = layer_idx < cfg.n_dense_layers
    self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
    self.attn = Attention(cfg)
    self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
    self.ffn = SwiGLU(cfg.d_model, cfg.dense_hidden) if self.is_dense else MoE(cfg)

  def forward(self, x, cos, sin, cache=None, use_cache=False, affect=None):
    a, new_cache = self.attn(self.attn_norm(x), cos, sin, cache, use_cache)
    x = x + a
    h = self.ffn_norm(x)
    if self.is_dense:
      return x + self.ffn(h), new_cache, None
    y, aux = self.ffn(h, affect)
    return x + y, new_cache, aux