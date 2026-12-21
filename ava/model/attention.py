import torch
import torch.nn.functional as F
from torch import nn
from .norm import RMSNorm
from .rope import apply_rope

# enable_gqa lets SDPA share KV heads without copying them (torch >= 2.5)
_HAS_GQA = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)

class Attention(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    self.qkv_proj = nn.Linear(cfg.d_model, (self.h + 2 * self.kv) * self.hd, bias=False)
    self.o_proj = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)
    self.q_norm = RMSNorm(self.hd, cfg.norm_eps)
    self.k_norm = RMSNorm(self.hd, cfg.norm_eps)

  def forward(self, x, cos, sin, cache=None, use_cache=False):
    B, T, _ = x.shape
    q, k, v = self.qkv_proj(x).split([self.h * self.hd, self.kv * self.hd, self.kv * self.hd], dim=-1)
    q = q.view(B, T, self.h, self.hd).transpose(1, 2)
    k = k.view(B, T, self.kv, self.hd).transpose(1, 2)
    v = v.view(B, T, self.kv, self.hd).transpose(1, 2)
    # QK-norm first, then RoPE; keys are cached already rotated
    q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)

    past = 0
    if cache is not None:
      past = cache[0].size(2)
      k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    new_cache = (k, v) if use_cache else None

    rep = self.h // self.kv
    kw = {}
    if rep > 1:
      if _HAS_GQA:
        kw["enable_gqa"] = True
      else:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

    mask, causal = None, False
    if past == 0:
      causal = True
    elif T > 1:
      # chunk on top of a cache: query i sits at global position past + i
      mask = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(diagonal=past)
    # single new token with a cache sees everything, no mask needed
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, **kw)
    return self.o_proj(out.transpose(1, 2).reshape(B, T, self.h * self.hd)), new_cache