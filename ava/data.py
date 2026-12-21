import glob, hashlib, json, os, pickle, zlib
from dataclasses import dataclass
import numpy as np

# ---------- filters ----------

@dataclass(frozen=True)
class FilterConfig:
  min_chars: int = 200
  max_chars: int = 200_000
  english: bool = True

DEFAULT_FILTERS = {
  "text": FilterConfig(),
  "dialogue": FilterConfig(min_chars=20, max_chars=100_000, english=False),
  "code": FilterConfig(min_chars=100, max_chars=100_000, english=False),
}

_STOP = frozenset(
  "the of and to a in is that it for was on with as are be this by at from or have an not but they his her you we had were which".split()
)

def looks_english(text, min_ratio=0.12, min_ascii=0.9):
  # cheap heuristic: mostly ascii and a healthy share of common English function words

  head = text[:4000]
  words = head.lower().split()
  if len(words) < 20:
    return False

  ascii_frac = sum(c < "\x80" for c in head) / len(head)
  hits = sum(w.strip(".,;:!?\"'()") in _STOP for w in words)
  return ascii_frac >= min_ascii and hits / len(words) >= min_ratio

def doc_text(doc):
  if isinstance(doc, str):
    return doc
  return "\n".join((m.get("content") or "") for m in doc)

def passes(text, f: FilterConfig):
  if not (f.min_chars <= len(text) <= f.max_chars):
    return False
  return looks_english(text) if f.english else True

# ---------- dedupe: exact hash + MinHash LSH ----------

_MASK = np.uint64(0xFFFFFFFF)

class Deduper:
  # 64 perms as 8 bands x 8 rows: catches pairs above ~0.77 Jaccard, keeps memory to 8 ints per doc
  def __init__(self, num_perm=64, bands=8, shingle=5, seed=1):
    rng = np.random.default_rng(seed)
    self.a = rng.integers(1, 2**32, num_perm, dtype=np.uint64) | np.uint64(1)
    self.b = rng.integers(0, 2**32, num_perm, dtype=np.uint64)
    self.bands, self.rows, self.shingle = bands, num_perm // bands, shingle
    self.exact = set()
    self.band_sets = [set() for _ in range(bands)]

  def _sig(self, text):
    words = text[:20_000].lower().split()
    k = self.shingle
    grams = [" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))]

    # crc32 not hash(): python's str hash is salted per process, which would break resume
    h = np.fromiter((zlib.crc32(g.encode()) for g in grams), dtype=np.uint64, count=len(grams))
    return ((h[:, None] * self.a[None, :] + self.b[None, :]) & _MASK).min(axis=0)

  def check(self, text):
    """Returns (status, doc_id). status is ok, exact or near. Only ok docs are remembered."""
    doc_id = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")

    if doc_id in self.exact:
      return "exact", doc_id

    sig = self._sig(text)
    r = self.rows
    keys = [
      int.from_bytes(hashlib.blake2b(sig[i * r:(i + 1) * r].tobytes(), digest_size=8).digest(), "little")
      for i in range(self.bands)
    ]

    if any(k in s for k, s in zip(keys, self.band_sets)):
      return "near", doc_id

    self.exact.add(doc_id)
    for k, s in zip(keys, self.band_sets):
      s.add(k)
    return "ok", doc_id

  def save(self, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
      pickle.dump((self.exact, self.band_sets), f, protocol=4)
    os.replace(tmp, path)

  def load(self, path):
    with open(path, "rb") as f:
      self.exact, self.band_sets = pickle.load(f)

# ---------- dialogue formatting ----------

_ROLE = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}

def encode_dialogue(tok, messages):
  ids = []
  for m in messages:
    role = _ROLE.get(m.get("role"))
    content = (m.get("content") or "").strip()
    if role is None or not content:
      continue

    ids += [tok.special(role)] + tok.encode(content) + [tok.special("<|end_of_turn|>")]
  return ids + [tok.eot_id] if ids else []

# ---------- sources ----------

class Source:
  def __init__(self, name, weight, kind="text"):
    self.name, self.weight, self.kind = name, weight, kind

  def stream(self, skip=0):
    raise NotImplementedError

class ListSource(Source):
  # in-memory source, used by tests
  def __init__(self, name, weight, docs, kind="text"):
    super().__init__(name, weight, kind)
    self.docs = docs

  def stream(self, skip=0):
    yield from self.docs[skip:]

class HFSource(Source):
  def __init__(self, name, weight, kind, path, config=None, split="train", field="text", seed=0):
    super().__init__(name, weight, kind)
    self.path, self.config, self.split, self.field, self.seed = path, config, split, field, seed

  def stream(self, skip=0):
    from datasets import load_dataset
    ds = load_dataset(self.path, self.config, split=self.split, streaming=True)
    # seeded shuffle first, then skip: the order is identical on resume
    ds = ds.shuffle(seed=self.seed, buffer_size=10_000)
    if skip:
      ds = ds.skip(skip)
    for row in ds:
      yield row[self.field]

# starting points only.
# confirm availability, field names and licences before a real run
DEFAULT_SOURCES = [
  HFSource("web", 0.45, "text", "HuggingFaceFW/fineweb-edu", "sample-10BT"),
  HFSource("dialogue", 0.20, "dialogue", "HuggingFaceTB/smoltalk", "all", field="messages"),
  HFSource("books", 0.15, "text", "manu/project_gutenberg", None, split="en"),
  HFSource("wiki", 0.10, "text", "wikimedia/wikipedia", "20231101.en"),
  HFSource("code", 0.05, "code", "codeparrot/codeparrot-clean", field="content"),
  HFSource("math", 0.05, "text", "open-web-math/open-web-math"),
]

# ---------- tokenizer training sample ----------

def write_tokenizer_sample(sources, out_path, total_chars=500_000_000, filters=DEFAULT_FILTERS):
  os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
  with open(out_path, "w", encoding="utf-8") as out:
    for s in sources:
      quota, written = int(total_chars * s.weight), 0
      for doc in s.stream():
        text = doc_text(doc)
        if not passes(text, filters[s.kind]):
          continue
        out.write(text.strip() + "\n")
        written += len(text)
        if written >= quota:
          break
      print(f"sample {s.name}: {written:,} chars")

# ---------- build shards ----------

def _atomic_json(path, obj):
  tmp = path + ".tmp"
  with open(tmp, "w") as f:
    json.dump(obj, f, indent=2)
  os.replace(tmp, path)

def _fresh_state(sources):
  return {
    "consumed": {s.name: 0 for s in sources},
    "tokens": {s.name: 0 for s in sources},
    "shards": [],
    "val": {"val_general": 0, "val_dialogue": 0},
    "dropped": {"filter": 0, "exact": 0, "near": 0, "empty": 0},
  }

def build(sources, tok, out_dir, total_tokens, shard_tokens=100_000_000, val_tokens=5_000_000, val_per_mille=3, seed=0, filters=DEFAULT_FILTERS, expected_vocab=32768):
  assert abs(sum(s.weight for s in sources) - 1.0) < 1e-6, "source weights must sum to 1"
  assert tok.vocab_size == expected_vocab and tok.vocab_size < 2**16, "uint16 shards need vocab < 65536"
  os.makedirs(out_dir, exist_ok=True)
  manifest_path = os.path.join(out_dir, "manifest.json")
  dedup_path = os.path.join(out_dir, "dedupe.pkl")

  state, dedup = _fresh_state(sources), Deduper()
  if os.path.exists(manifest_path):
    with open(manifest_path) as f:
      state = json.load(f)
    dedup.load(dedup_path)
    print(f"resuming: {len(state['shards'])} shards, consumed={state['consumed']}")

  # val files are opened append-only; anything past the last checkpoint is cut off first
  vals = {}
  for name, n in state["val"].items():
    path = os.path.join(out_dir, f"{name}.bin")
    if os.path.exists(path):
      os.truncate(path, n * 2)
    vals[name] = open(path, "ab")

  quota = {s.name: int(total_tokens * s.weight) for s in sources}
  iters = {s.name: iter(s.stream(skip=state["consumed"][s.name])) for s in sources}
  rng = np.random.default_rng([seed, len(state["shards"])])
  buf, buf_n = [], 0

  def checkpoint():
    for f in vals.values():
      f.flush()
      os.fsync(f.fileno())
    dedup.save(dedup_path)
    _atomic_json(manifest_path, state)

  def flush():
    nonlocal buf, buf_n
    if buf_n:
      name = f"train_{len(state['shards']):05d}.bin"
      np.concatenate(buf).tofile(os.path.join(out_dir, name))
      state["shards"].append({"file": name, "tokens": buf_n})
      print(f"wrote {name}: {buf_n:,} tokens, tokens/source={state['tokens']}")
      buf, buf_n = [], 0
    checkpoint()

  while True:
    live = [s for s in sources if s.name in iters and state["tokens"][s.name] < quota[s.name]]
    if not live:
      break
    remaining = np.array([quota[s.name] - state["tokens"][s.name] for s in live], dtype=float)
    s = live[rng.choice(len(live), p=remaining / remaining.sum())]
    try:
      doc = next(iters[s.name])
    except StopIteration:
      print(f"source {s.name} exhausted at {state['tokens'][s.name]:,} tokens")
      del iters[s.name]
      continue
    state["consumed"][s.name] += 1

    text = doc_text(doc)
    if not passes(text, filters[s.kind]):
      state["dropped"]["filter"] += 1
      continue
    status, doc_id = dedup.check(text)
    if status != "ok":
      state["dropped"][status] += 1
      continue
    ids = encode_dialogue(tok, doc) if s.kind == "dialogue" else tok.encode_doc(text)
    if not ids:
      state["dropped"]["empty"] += 1
      continue
    arr = np.asarray(ids, dtype=np.uint16)

    # dedupe ran first, so a held-out doc has no near-twin in train
    val_name = "val_dialogue" if s.kind == "dialogue" else "val_general"
    if doc_id % 1000 < val_per_mille and state["val"][val_name] < val_tokens:
      vals[val_name].write(arr.tobytes())
      state["val"][val_name] += len(arr)
    else:
      buf.append(arr)
      buf_n += len(arr)
      state["tokens"][s.name] += len(arr)
      if buf_n >= shard_tokens:
        flush()

  flush()
  for f in vals.values():
    f.close()
  print(f"done. dropped={state['dropped']} val={state['val']}")
  return state

# ---------- loader ----------

class ShardLoader:
  """
  One pass over the shards in a fixed shuffled block order, so a batch depends only on (seed, step). Resuming means passing the saved step back in; nothing else to restore.
  """
  def __init__(self, data_dir, split, seq_len, seed=0, shuffle=True):
    pattern = "train_*.bin" if split == "train" else f"{split}.bin"
    self.files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not self.files:
      raise FileNotFoundError(f"no shards match {pattern} in {data_dir}")
    self.seq_len = seq_len
    sizes = [os.path.getsize(f) // 2 for f in self.files]

    # a block needs seq_len + 1 tokens (inputs plus the shifted target), and never spans shards
    blocks = [max(0, (n - 1) // seq_len) for n in sizes]
    self.cum = np.cumsum(blocks)
    self.n_blocks = int(self.cum[-1])

    assert self.n_blocks > 0, "not enough tokens for one block"
    self.order = np.random.default_rng(seed).permutation(self.n_blocks) if shuffle else np.arange(self.n_blocks)
    self._maps = {}

  def _shard(self, i):
    if i not in self._maps:
      self._maps[i] = np.memmap(self.files[i], dtype=np.uint16, mode="r")
    return self._maps[i]

  def block(self, k):
    b = int(self.order[k % self.n_blocks])
    s = int(np.searchsorted(self.cum, b, side="right"))
    local = b - (int(self.cum[s - 1]) if s else 0)
    off = local * self.seq_len
    return self._shard(s)[off:off + self.seq_len + 1]

  def steps_per_epoch(self, n_seqs):
    return self.n_blocks // n_seqs

  def get_batch(self, step, n_seqs):
    import torch
    rows = np.stack([self.block(step * n_seqs + i) for i in range(n_seqs)]).astype(np.int64)
    t = torch.from_numpy(rows)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()