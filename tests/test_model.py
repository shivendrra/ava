import math
import torch
import torch.nn.functional as F
from ava.config import ModelConfig, count_params
from ava.model import AvaModel

V, D = 256, 64

def tiny(**kw):
  base = dict(
    vocab_size=V, d_model=D, n_layers=3, n_dense_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
    n_experts=8, top_k=2, n_shared=1, expert_hidden=32, dense_hidden=96, max_seq_len=64,
  )
  base.update(kw)
  return ModelConfig(**base)

def test_param_counts_match_config():
  for kw in [{}, {"tie_embeddings": False}, {"n_shared": 2}]:
    cfg = tiny(**kw)
    got = AvaModel(cfg).num_params()
    want = count_params(cfg)
    assert got["total"] == want["total"] and got["active"] == want["active"]

def test_shapes_loss_and_hooks():
  torch.manual_seed(0)
  m = AvaModel(tiny(n_memory_slots=3, affect_dim=8, hook_layer=1)).eval()
  idx = torch.randint(0, V, (2, 10))
  base = m(idx)
  assert base.logits.shape == (2, 10, V)
  mem, aff = torch.randn(2, 3, D), torch.randn(2, 8)
  out = m(idx, memory=mem, affect=aff)
  assert out.logits.shape == (2, 10, V) and out.hidden.shape == (2, 13, D)
  assert not torch.allclose(base.logits, out.logits)
  # affect of zeros must be a no-op, so Phase 1 behaviour is unchanged
  assert torch.allclose(base.logits, m(idx, affect=torch.zeros(2, 8)).logits)
  tgt = torch.randint(0, V, (2, 10))
  loss = m(idx, targets=tgt).loss
  assert loss.shape == () and abs(loss.item() - math.log(V)) < 1.0

def test_chunked_loss_matches_full_logits():
  torch.manual_seed(0)
  m = AvaModel(tiny()).eval()
  m.ce_chunk = 7
  idx = torch.randint(0, V, (2, 12))
  tgt = torch.randint(0, V, (2, 12))
  want = F.cross_entropy(m(idx).logits.view(-1, V), tgt.view(-1))
  assert torch.allclose(m(idx, targets=tgt).loss, want, atol=1e-5)

def test_causality():
  torch.manual_seed(0)
  m = AvaModel(tiny()).eval()
  a = torch.randint(0, V, (1, 16))
  b = a.clone()
  b[0, 8] = (b[0, 8] + 1) % V
  with torch.no_grad():
    la, lb = m(a).logits, m(b).logits
  assert torch.allclose(la[:, :8], lb[:, :8], atol=1e-5)
  assert not torch.allclose(la[:, 8:], lb[:, 8:])

def test_expert_load_balances():
  torch.manual_seed(0)
  m = AvaModel(tiny(bias_rate=0.002)).train()
  loads = []
  for step in range(220):
    m(torch.randint(0, V, (8, 32)))
    stats = m.end_step()
    if step >= 200:
      loads.append(stats["load"])
  load = torch.stack(loads).mean(0)  # (moe layers, experts), fractions summing to 1
  assert (load.max(-1).values <= 1.5 / 8).all()

def test_aux_mode_has_loss_and_router_gradient():
  torch.manual_seed(0)
  m = AvaModel(tiny(balance="aux")).train()
  idx = torch.randint(0, V, (2, 16))
  out = m(idx, targets=idx)
  assert out.aux_loss.item() > 0
  (out.loss + out.aux_loss).backward()
  assert m.blocks[1].ffn.router.weight.grad is not None

def test_kv_cache_matches_full_forward():
  torch.manual_seed(0)
  m = AvaModel(tiny()).eval()
  idx = torch.randint(0, V, (2, 20))
  with torch.no_grad():
    full = m(idx).logits
    out = m(idx[:, :12], use_cache=True)
    parts, cache = [out.logits], out.cache
    out = m(idx[:, 12:15], cache=cache, use_cache=True)  # multi-token chunk, exercises the mask path
    parts.append(out.logits)
    cache = out.cache
    for t in range(15, 20):  # then one token at a time
      out = m(idx[:, t:t + 1], cache=cache, use_cache=True)
      parts.append(out.logits)
      cache = out.cache
  assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-4)