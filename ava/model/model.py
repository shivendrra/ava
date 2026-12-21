import math
from typing import NamedTuple, Optional
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from .block import Block
from .norm import RMSNorm
from .rope import build_rope

class ModelOutput(NamedTuple):
  logits: Optional[torch.Tensor]
  loss: Optional[torch.Tensor]
  aux_loss: torch.Tensor
  hidden: Optional[torch.Tensor]   # hook 3: (B, memory + T, d_model) after block `hook_layer`
  cache: Optional[list]

def _ce_chunk(h, w, t):
  return F.cross_entropy(F.linear(h, w).float(), t, ignore_index=-100, reduction="sum")

def chunked_ce(h, w, targets, chunk):
  # full (B*T, vocab) fp32 logits would be several GB; recompute them chunk by chunk instead
  h, t = h.reshape(-1, h.size(-1)), targets.reshape(-1)
  total = h.new_zeros((), dtype=torch.float32)
  for i in range(0, h.size(0), chunk):
    total = total + checkpoint(_ce_chunk, h[i:i + chunk], w, t[i:i + chunk], use_reentrant=False)
  return total / (t != -100).sum().clamp_min(1)

class AvaModel(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.ce_chunk = 4096
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
    self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
    self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
    self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    # hook 2: only exists when affect_dim > 0, so Phase 1 adds no parameters
    self.affect_proj = nn.Linear(cfg.affect_dim, cfg.d_model, bias=False) if cfg.affect_dim > 0 else None
    cos, sin = build_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    self.register_buffer("rope_cos", cos, persistent=False)
    self.register_buffer("rope_sin", sin, persistent=False)
    self._init_weights()

  def _init_weights(self):
    std = 0.02
    res_std = std / math.sqrt(2 * self.cfg.n_layers)
    for name, p in self.named_parameters():
      if p.dim() < 2:
        continue  # norm gains stay at 1
      # layers that write into the residual stream start smaller so depth doesn't blow it up
      s = res_std if name.endswith(("o_proj.weight", "down.weight", "w_down")) else std
      nn.init.normal_(p, mean=0.0, std=s)

  @property
  def head_weight(self):
    return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

  def num_params(self):
    """Counted from real tensors, so it checks count_params in config.py."""
    total = sum(p.numel() for p in self.parameters())
    inactive = 0
    for b in self.blocks:
      if not b.is_dense:
        per_expert = (b.ffn.w_gu.numel() + b.ffn.w_down.numel()) // b.ffn.E
        inactive += (b.ffn.E - b.ffn.k) * per_expert
    return {"total": total, "active": total - inactive}

  @torch.no_grad()
  def end_step(self):
    """Call once per optimizer step: updates router biases, returns load/entropy stats."""
    loads, ents = [], []
    for b in self.blocks:
      if not b.is_dense:
        f, e = b.ffn.router.end_step()
        loads.append(f)
        ents.append(e)
    return {"load": torch.stack(loads), "entropy": torch.stack(ents)} if loads else {}

  def forward(self, idx, targets=None, cache=None, use_cache=False, memory=None, affect=None,
              last_only=False, return_logits=False):
    x = self.tok_emb(idx)
    M = 0
    if memory is not None:
      # hook 1: memory slots become extra positions in front of the tokens, prefill only
      assert cache is None, "memory slots are prepended on the first call only"
      M = memory.size(1)
      x = torch.cat([memory.to(x.dtype), x], dim=1)
    past = cache[0][0].size(2) if cache is not None else 0
    S = x.size(1)
    assert past + S <= self.cfg.max_seq_len, "sequence (memory + tokens) exceeds max_seq_len"
    cos, sin = self.rope_cos[past:past + S], self.rope_sin[past:past + S]

    aff = None
    if affect is not None:
      assert self.affect_proj is not None, "set affect_dim > 0 in the config to use affect"
      aff = self.affect_proj(affect.to(x.dtype))[:, None, :]  # (B, 1, d_model)

    aux_total = torch.zeros((), device=x.device)
    hidden, new_cache = None, []
    for i, blk in enumerate(self.blocks):
      x, c, aux = blk(x, cos, sin, None if cache is None else cache[i], use_cache, aff)
      if use_cache:
        new_cache.append(c)
      if aux is not None:
        aux_total = aux_total + aux
      if i == self.cfg.hook_layer:
        hidden = x

    x = self.norm(x)
    if M:
      x = x[:, M:]
    logits = loss = None
    if targets is not None:
      loss = chunked_ce(x, self.head_weight, targets, self.ce_chunk)
      if return_logits:
        logits = F.linear(x, self.head_weight).float()
    else:
      if last_only:
        x = x[:, -1:]
      logits = F.linear(x, self.head_weight).float()
    return ModelOutput(logits, loss, aux_total, hidden, new_cache if use_cache else None)