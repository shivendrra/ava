from dataclasses import dataclass, field, replace
import math

@dataclass(frozen=True)
class ModelConfig:
  vocab_size: int = 32768
  d_model: int = 768
  n_layers: int = 20
  n_dense_layers: int = 1        # first layer is dense, rest are MoE
  n_heads: int = 12
  n_kv_heads: int = 4
  head_dim: int = 64
  n_experts: int = 16
  top_k: int = 2
  n_shared: int = 1
  expert_hidden: int = 512
  dense_hidden: int = 1536       # = (top_k + n_shared) * expert_hidden, so dense layer matches MoE active compute
  max_seq_len: int = 2048
  rope_theta: float = 10000.0
  norm_eps: float = 1e-5
  tie_embeddings: bool = True
  # hooks for later phases, inert in phase 1
  n_memory_slots: int = 0
  affect_dim: int = 0
  hook_layer: int = -1           # layer whose hidden states are returned, -1 = off
  balance: str = "bias"          # "bias" (default) or "aux" (aux loss + router z-loss)
  bias_rate: float = 1e-3
  aux_coef: float = 1e-2
  z_coef: float = 1e-3

  def __post_init__(self):
    assert self.n_heads * self.head_dim == self.d_model, "heads * head_dim must equal d_model"
    assert self.n_heads % self.n_kv_heads == 0, "GQA needs n_heads divisible by n_kv_heads"
    assert self.top_k <= self.n_experts
    assert 0 <= self.n_dense_layers <= self.n_layers

@dataclass(frozen=True)
class TrainConfig:
  total_tokens: int = 8_000_000_000
  batch_tokens: int = 524_288    # global batch in tokens
  micro_batch_seqs: int = 16     # sequences per forward pass, tune to GPU memory
  peak_lr: float = 6e-4
  min_lr_ratio: float = 0.1
  warmup_frac: float = 0.015
  weight_decay: float = 0.1
  betas: tuple = (0.9, 0.95)
  grad_clip: float = 1.0
  ckpt_interval: int = 500
  eval_interval: int = 500
  seed: int = 1337

  def total_steps(self) -> int:
    return self.total_tokens // self.batch_tokens

  def warmup_steps(self) -> int:
    return max(1, math.ceil(self.warmup_frac * self.total_steps()))

  def accum_steps(self, seq_len: int) -> int:
    per_micro = self.micro_batch_seqs * seq_len
    assert self.batch_tokens % per_micro == 0, "batch_tokens must be a multiple of micro batch tokens"
    return self.batch_tokens // per_micro

def _swiglu(d, h):
  return 3 * d * h  # gate, up, down

def _attn(c):
  q = c.d_model * c.n_heads * c.head_dim
  kv = 2 * c.d_model * c.n_kv_heads * c.head_dim
  o = c.n_heads * c.head_dim * c.d_model
  qk_norm = 2 * c.head_dim
  return q + kv + o + qk_norm

def count_params(c: ModelConfig) -> dict:
  """Exact counts. Active = params touched per token; tied embeddings counted once."""
  emb = c.vocab_size * c.d_model * (1 if c.tie_embeddings else 2)
  norms_per_layer = 2 * c.d_model
  attn = _attn(c)
  n_moe = c.n_layers - c.n_dense_layers

  dense_layer = attn + norms_per_layer + _swiglu(c.d_model, c.dense_hidden)
  router = c.d_model * c.n_experts
  shared = c.n_shared * _swiglu(c.d_model, c.expert_hidden)
  routed_total = c.n_experts * _swiglu(c.d_model, c.expert_hidden)
  routed_active = c.top_k * _swiglu(c.d_model, c.expert_hidden)

  moe_total = attn + norms_per_layer + router + shared + routed_total
  moe_active = attn + norms_per_layer + router + shared + routed_active
  final_norm = c.d_model

  base = emb + c.n_dense_layers * dense_layer + final_norm
  return {
    "embedding": emb,
    "total": base + n_moe * moe_total,
    "active": base + n_moe * moe_active,
  }

PRESETS = {
  "ava_130m": ModelConfig(),
}

def get_preset(name: str, **overrides) -> ModelConfig:
  return replace(PRESETS[name], **overrides)

def dense_equivalent(cfg: ModelConfig, multiple: int = 8) -> ModelConfig:
  """Same attention, depth and embeddings; every layer is one dense SwiGLU sized so active params match cfg."""
  target = count_params(cfg)["active"]

  # everything except the feed-forward width, which is the one unknown
  fixed = count_params(replace(cfg, n_dense_layers=cfg.n_layers, dense_hidden=0))["active"]
  per_unit = 3 * cfg.d_model * cfg.n_layers  # params added per unit of hidden width
  h = round(((target - fixed) / per_unit) / multiple) * multiple
  return replace(cfg, n_dense_layers=cfg.n_layers, dense_hidden=max(multiple, h))

if __name__ == "__main__":
  for name in PRESETS:
    p = count_params(get_preset(name))
    print(name, {k: f"{v / 1e6:.2f}M" for k, v in p.items()})