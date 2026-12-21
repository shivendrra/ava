# tests/test_train.py
import dataclasses
import numpy as np
import torch
from ava.config import ModelConfig, TrainConfig
from ava.model import AvaModel
from ava.train import lr_at, make_optimizer, train

V, SEQ = 256, 32

def tiny_model(seed=0):
  torch.manual_seed(seed)
  return AvaModel(ModelConfig(
    vocab_size=V, d_model=64, n_layers=3, n_dense_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
    n_experts=8, top_k=2, n_shared=1, expert_hidden=32, dense_hidden=96, max_seq_len=64,
  ))

def tcfg(steps, micro=4, **kw):
  base = dict(
    total_tokens=steps * 512, batch_tokens=512, micro_batch_seqs=micro, peak_lr=3e-3,
    warmup_frac=0.1, ckpt_interval=1000, eval_interval=1000,
  )
  base.update(kw)
  return TrainConfig(**base)

def write_shards(d):
  # a periodic stream is learnable, so loss has to fall
  pattern = (np.arange(20_000) % 17).astype(np.uint16)
  pattern.tofile(d / "train_00000.bin")
  pattern[:4_000].tofile(d / "val_general.bin")

def run(model, t, data, out, **kw):
  return train(model, t, str(data), str(out), seq_len=SEQ, device="cpu", log_interval=1, **kw)

def test_lr_schedule_shape():
  t = TrainConfig(total_tokens=100 * 524_288, warmup_frac=0.1)
  warm, total = t.warmup_steps(), t.total_steps()
  assert 0 < lr_at(0, t) < t.peak_lr
  assert abs(lr_at(warm - 1, t) - t.peak_lr) < 1e-12
  assert abs(lr_at(total, t) - t.peak_lr * t.min_lr_ratio) < 1e-12
  seq = [lr_at(s, t) for s in range(warm, total)]
  assert all(a >= b for a, b in zip(seq, seq[1:]))

def test_decay_groups_exclude_norms_and_embeddings():
  m = tiny_model()
  opt = make_optimizer(m, tcfg(10), "cpu")
  decayed = {id(p) for p in opt.param_groups[0]["params"]}
  assert id(m.tok_emb.weight) not in decayed
  assert all(p.dim() >= 2 for p in opt.param_groups[0]["params"])
  assert all(p.dim() < 2 or p is m.tok_emb.weight for p in opt.param_groups[1]["params"])
  assert id(m.blocks[1].ffn.w_gu) in decayed

def test_loss_decreases(tmp_path):
  write_shards(tmp_path)
  res = run(tiny_model(), tcfg(30), tmp_path, tmp_path / "run")
  assert res["step"] == 30 and res["skipped"] == 0
  assert res["losses"][-1] < res["losses"][0] - 1.0

def test_gradient_accumulation_matches_big_batch(tmp_path):
  write_shards(tmp_path)
  a, b = tiny_model(), tiny_model()
  run(a, tcfg(10, micro=4), tmp_path, tmp_path / "a", max_steps=1)   # 4 micro-batches of 4
  run(b, tcfg(10, micro=16), tmp_path, tmp_path / "b", max_steps=1)  # 1 micro-batch of 16
  for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
    assert torch.allclose(pa, pb, atol=1e-5), n

def test_resume_matches_uninterrupted(tmp_path):
  write_shards(tmp_path)
  t = tcfg(12)
  full = tiny_model()
  run(full, t, tmp_path, tmp_path / "full")
  run(tiny_model(), t, tmp_path, tmp_path / "split", max_steps=6)
  resumed = tiny_model(seed=99)  # different init, so only the checkpoint can make it match
  res = run(resumed, t, tmp_path, tmp_path / "split")
  assert res["step"] == 12 and len(res["losses"]) == 6
  for (n, ta), tb in zip(full.state_dict().items(), resumed.state_dict().values()):
    if ta.is_floating_point():
      assert torch.allclose(ta, tb, atol=1e-5), n