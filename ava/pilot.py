import dataclasses, json, os, statistics
from dataclasses import dataclass
from .config import ModelConfig, TrainConfig, dense_equivalent

BASE_BATCH = 131_072        # tokens per step: 4 micro-batches of 16 x 2048
EVAL_TOKENS = 26_214_400    # evaluate about every 26M tokens, whatever the batch size
CKPT_TOKENS = 65_536_000
LR_GRID = (6e-4, 8e-4, 1e-3)
NOISE = 0.01                # one seed per run: val-loss gaps below this are not real

def pilot_config(**overrides) -> ModelConfig:
  # ~21M active. Same shape as the real model (GQA, 16 experts, top-2, 1 shared, dense first layer),
  # with the real 32k vocab so the same shards and tokenizer work unchanged.
  base = ModelConfig(
    d_model=384, n_layers=8, n_dense_layers=1, n_heads=6, n_kv_heads=2, head_dim=64,
    n_experts=16, top_k=2, n_shared=1, expert_hidden=192, dense_hidden=576,
  )
  return dataclasses.replace(base, **overrides)

@dataclass(frozen=True)
class RunSpec:
  name: str
  lr: float
  batch_tokens: int
  balance: str = "bias"
  dense: bool = False

def model_config(spec: RunSpec) -> ModelConfig:
  cfg = pilot_config(balance=spec.balance)
  return dense_equivalent(cfg) if spec.dense else cfg

def plan(stage, best_lr=None):
  if stage == "lr":
    return [RunSpec(f"pilot_lr{lr * 1e4:.0f}e-4", lr, BASE_BATCH) for lr in LR_GRID]
  if stage == "dense":
    # the baseline gets its own LR check, so the comparison isn't tuned for one side only
    return [RunSpec(f"pilot_dense_lr{lr * 1e4:.0f}e-4", lr, BASE_BATCH, dense=True) for lr in (6e-4, 1e-3)]
  if best_lr is None:
    raise ValueError("this stage needs --best-lr, taken from the lr stage")
  if stage == "batch":
    return [RunSpec("pilot_bs65k", best_lr, 65_536)]
  if stage == "balance":
    return [RunSpec("pilot_aux", best_lr, BASE_BATCH, "aux")]
  raise ValueError(f"unknown stage: {stage}")

def train_config(spec: RunSpec, total_tokens: int) -> TrainConfig:
  return TrainConfig(
    total_tokens=total_tokens, batch_tokens=spec.batch_tokens, micro_batch_seqs=16,
    peak_lr=spec.lr, warmup_frac=0.02,
    eval_interval=max(1, EVAL_TOKENS // spec.batch_tokens),
    ckpt_interval=max(1, CKPT_TOKENS // spec.batch_tokens),
  )

# ---------- reading results ----------

def read_log(path):
  recs = []
  with open(path) as f:
    for line in f:
      line = line.strip()
      if not line: continue
      try: recs.append(json.loads(line))
      except json.JSONDecodeError: pass  # a torn last line after a crash
  return recs

def _flags(row):
  out = []
  if row["skipped"]: out.append("skipped steps")
  if row["max_grad_norm"] > 20: out.append("grad spikes")
  if row["load_max"] is not None and row["load_max"] > 3: out.append("expert collapse")
  return out

def summarize_run(run_dir):
  path = os.path.join(run_dir, "log.jsonl")
  if not os.path.exists(path): return None

  recs = read_log(path)
  tr = [r for r in recs if r.get("event") == "train"]
  ev = [r for r in recs if r.get("event") == "eval"]
  if not tr: return None

  settled = tr[len(tr) // 10:]  # judge stability after the warmup transient
  last = ev[-1] if ev else {}
  row = {
    "name": os.path.basename(os.path.normpath(run_dir)),
    "tokens": tr[-1]["tokens"],
    "train_loss": statistics.mean(r["loss"] for r in tr[-20:]),
    "val_general": last.get("val_general"),
    "val_dialogue": last.get("val_dialogue"),
    "tok_s": statistics.median(r["tok_s"] for r in tr),
    "max_grad_norm": max(r["grad_norm"] for r in settled),
    "skipped": tr[-1].get("skipped", 0),
    "load_max": tr[-1].get("load_max"),
    "entropy": tr[-1].get("router_entropy"),
  }
  row["flags"] = _flags(row)
  return row

def pick_best(rows):
  """Lowest general val loss among runs that finished and look stable. Returns (name, margin to runner-up)."""
  if not rows: return None, None

  full = max(r["tokens"] for r in rows)
  ok = sorted(
    (r for r in rows if r["val_general"] is not None and not r["flags"] and r["tokens"] >= 0.99 * full),
    key=lambda r: r["val_general"],
  )

  if not ok:
    return None, None
  margin = ok[1]["val_general"] - ok[0]["val_general"] if len(ok) > 1 else None
  return ok[0]["name"], margin

def _f(v, spec):
  return "-" if v is None else format(v, spec)

def format_table(rows):
  lines = [f"{'run':<22}{'Mtok':>7}{'train':>8}{'val_gen':>9}{'val_dlg':>9}{'tok/s':>9}{'gn_max':>8}{'load_max':>9}{'entropy':>8}  flags"]
  for r in sorted(rows, key=lambda r: (r["val_general"] is None, r["val_general"] or 0)):
    lines.append(
      f"{r['name']:<22}{r['tokens'] / 1e6:>7.0f}{r['train_loss']:>8.3f}{_f(r['val_general'], '.4f'):>9}"
      f"{_f(r['val_dialogue'], '.4f'):>9}{r['tok_s']:>9.0f}{r['max_grad_norm']:>8.2f}"
      f"{_f(r['load_max'], '.2f'):>9}{_f(r['entropy'], '.2f'):>8}  {', '.join(r['flags'])}"
    )
  return "\n".join(lines)

def report(run_dirs):
  rows = [r for r in (summarize_run(d) for d in run_dirs) if r]
  if not rows:
    return "no pilot logs found"
  best, margin = pick_best(rows)
  if best is None:
    verdict = "no finished, stable run to rank yet"
  else:
    verdict = f"best on val_general: {best}"
    if margin is not None:
      note = ", within single-seed noise: decide on stability and cost" if margin < NOISE else ""
      verdict += f" (margin {margin:.4f} over the runner-up{note})"
  return format_table(rows) + "\n\n" + verdict