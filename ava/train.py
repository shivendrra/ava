# ava/train.py
import dataclasses, glob, json, math, os, time
import torch
from .data import ShardLoader

def lr_at(step, t):
  # pure function of the step, so resuming needs no scheduler state
  warm, total = t.warmup_steps(), t.total_steps()
  floor = t.peak_lr * t.min_lr_ratio
  if step < warm:
    return t.peak_lr * (step + 1) / warm
  progress = min(1.0, (step - warm) / max(1, total - warm))
  return floor + (t.peak_lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))

def make_optimizer(model, t, device):
  decay, no_decay = [], []
  for name, p in model.named_parameters():
    # matrices decay; norm gains and the embedding table do not
    (no_decay if p.dim() < 2 or name == "tok_emb.weight" else decay).append(p)
  groups = [
    {"params": decay, "weight_decay": t.weight_decay},
    {"params": no_decay, "weight_decay": 0.0},
  ]
  return torch.optim.AdamW(groups, lr=t.peak_lr, betas=t.betas, fused=device.startswith("cuda"))

def compile_parts(model):
  # MoE dispatch has data-dependent shapes, so only the fixed-shape parts are compiled
  for b in model.blocks:
    b.attn.compile()
    part = b.ffn if b.is_dense else b.ffn.shared
    if part is not None:
      part.compile()

# ---------- checkpoints ----------

def save_ckpt(dirpath, model, opt, step, tcfg, keep):
  state = {
    "model": model.state_dict(),
    "opt": opt.state_dict(),
    "step": step,
    "rng": {
      "cpu": torch.get_rng_state(),
      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    },
    "model_cfg": dataclasses.asdict(model.cfg),
    "train_cfg": dataclasses.asdict(tcfg),
  }
  path = os.path.join(dirpath, f"ckpt_{step:08d}.pt")
  torch.save(state, path + ".tmp")
  os.replace(path + ".tmp", path)  # atomic: an interrupted save never leaves a half file
  for old in sorted(glob.glob(os.path.join(dirpath, "ckpt_*.pt")))[:-keep]:
    os.remove(old)

def latest_ckpt(dirpath):
  files = sorted(glob.glob(os.path.join(dirpath, "ckpt_*.pt")))
  return files[-1] if files else None

# ---------- eval + logging ----------

@torch.no_grad()
def eval_loss(model, loader, n, micro, device, amp):
  model.eval()
  n = min(n, max(1, loader.n_blocks // micro))
  total = torch.zeros((), device=device)
  for i in range(n):
    x, y = loader.get_batch(i, micro)
    with torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=amp):
      total += model(x.to(device), targets=y.to(device)).loss.detach()
  model.train()
  return (total / n).item()

def _gpu_util():
  try:
    import pynvml
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(0)).gpu
  except Exception:
    return None

class Logger:
  def __init__(self, path):
    self.f = open(path, "a", buffering=1)

  def write(self, rec, echo=None):
    self.f.write(json.dumps({"time": round(time.time(), 1), **rec}) + "\n")
    if echo:
      print(echo, flush=True)

# ---------- the loop ----------

def train(model, tcfg, data_dir, out_dir, seq_len=2048, device="cuda", compile=False, log_interval=10, eval_batches=20, keep=2, max_steps=None, peak_tflops=None, resume=True):
  os.makedirs(out_dir, exist_ok=True)
  ckpt_dir = os.path.join(out_dir, "checkpoints")
  os.makedirs(ckpt_dir, exist_ok=True)
  log = Logger(os.path.join(out_dir, "log.jsonl"))
  amp = device.startswith("cuda")
  dev_type = "cuda" if amp else "cpu"
  torch.set_float32_matmul_precision("high")

  model.to(device)
  opt = make_optimizer(model, tcfg, device)
  accum, micro = tcfg.accum_steps(seq_len), tcfg.micro_batch_seqs
  total = tcfg.total_steps()
  stop = min(total, max_steps) if max_steps else total

  loader = ShardLoader(data_dir, "train", seq_len, seed=tcfg.seed)
  val = {}
  for name in ("val_general", "val_dialogue"):
    try:
      val[name] = ShardLoader(data_dir, name, seq_len, shuffle=False)
    except (FileNotFoundError, AssertionError):
      pass  # e.g. no dialogue held out yet
  needed = total * accum * micro
  if needed > loader.n_blocks:
    print(f"warning: run needs {needed:,} blocks but train data has {loader.n_blocks:,}; data will repeat")

  step = 0
  path = latest_ckpt(ckpt_dir) if resume else None
  if path:
    ck = torch.load(path, map_location=device, weights_only=False)
    # data position is the step, so batch size and seed must match for the stream to line up
    assert ck["train_cfg"]["batch_tokens"] == tcfg.batch_tokens and ck["train_cfg"]["seed"] == tcfg.seed
    assert ck["model_cfg"] == dataclasses.asdict(model.cfg), "model config changed since the checkpoint"
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["rng"]["cpu"].cpu())
    if ck["rng"]["cuda"] is not None and torch.cuda.is_available():
      torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
    step = ck["step"]
    print(f"resumed from {path} at step {step}")
  if compile:
    compile_parts(model)

  cfg = model.cfg
  flops_tok = 6 * model.num_params()["active"] + 12 * cfg.n_layers * cfg.d_model * seq_len
  model.train()
  losses, skipped, busy = [], 0, 0.0
  t_last, step_last = time.perf_counter(), step

  def housekeeping(stats, final):
    nonlocal busy
    t = time.perf_counter()
    if step % tcfg.eval_interval == 0 or final:
      rec = {"event": "eval", "step": step}
      for name, ld in val.items():
        rec[name] = eval_loss(model, ld, eval_batches, micro, device, amp)
      if stats:
        rec["expert_load"], rec["router_entropy"] = stats["load"].tolist(), stats["entropy"].tolist()
      log.write(rec, "eval  " + "  ".join(f"{k}={v:.4f}" for k, v in rec.items() if k.startswith("val")))
    if step % tcfg.ckpt_interval == 0 or final:
      save_ckpt(ckpt_dir, model, opt, step, tcfg, keep)
    busy += time.perf_counter() - t

  stats = {}
  try:
    while step < stop:
      lr = lr_at(step, tcfg)
      for g in opt.param_groups:
        g["lr"] = lr
      loss_sum = torch.zeros((), device=device)
      for m in range(accum):
        # one place decides which blocks a micro-batch reads (the spot to change for multi-GPU)
        x, y = loader.get_batch(step * accum + m, micro)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
          out = model(x, targets=y)
        # each micro-batch is a mean, so divide by accum to get the mean over the whole batch
        ((out.loss + out.aux_loss) / accum).backward()
        loss_sum += out.loss.detach() / accum
      gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
      if torch.isfinite(gn):
        opt.step()
      else:
        skipped += 1  # a bad batch must not poison the weights or optimizer state
      opt.zero_grad(set_to_none=True)
      stats = model.end_step()  # router biases + load stats, once per optimizer step
      step += 1
      losses.append(float(loss_sum))

      if step % log_interval == 0 or step == stop:
        if amp:
          torch.cuda.synchronize()
        now = time.perf_counter()
        tps = (step - step_last) * tcfg.batch_tokens / max(1e-9, now - t_last - busy)
        rec = {
          "event": "train", "step": step, "tokens": step * tcfg.batch_tokens, "loss": losses[-1],
          "lr": lr, "grad_norm": float(gn), "tok_s": tps, "skipped": skipped,
        }
        if peak_tflops:
          rec["mfu"] = tps * flops_tok / (peak_tflops * 1e12)
        if amp:
          rec["mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
          rec["gpu_util"] = _gpu_util()
        if stats:
          E = stats["load"].size(-1)
          rec["load_max"] = (stats["load"].max(-1).values * E).mean().item()  # 1.0 = perfectly even
          rec["load_min"] = (stats["load"].min(-1).values * E).mean().item()
          rec["router_entropy"] = stats["entropy"].mean().item()
        log.write(rec, f"step {step}/{stop}  loss {losses[-1]:.4f}  lr {lr:.2e}  gn {float(gn):.2f}  tok/s {tps:,.0f}")
        t_last, step_last, busy = now, step, 0.0
      housekeeping(stats, final=(step == stop))
  except KeyboardInterrupt:
    print("interrupted: saving checkpoint")
    save_ckpt(ckpt_dir, model, opt, step, tcfg, keep)
  return {"step": step, "losses": losses, "skipped": skipped}