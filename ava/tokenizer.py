import base64, json, os
import tiktoken

N_SPECIAL = 256

# Single-digit splitting (Llama-style) helps small models with arithmetic
# Non-possessive quantifiers keep the regex identical in the trainer's engine and tiktoken's

SPLIT_PATTERN = (
  r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
  r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)

_NAMED = [
  "<|pad|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end_of_turn|>",
  "<|mem_read_start|>", "<|mem_read_end|>", "<|mem_write_start|>", "<|mem_write_end|>",
  "<|affect|>",
  "<|audio_start|>", "<|audio_end|>", "<|image_start|>", "<|image_end|>",
  "<|audio_pad|>", "<|image_pad|>",
]

# Spare slots are reserved now so later phases never force retraining.
SPECIAL_TOKENS = _NAMED + [f"<|spare_{i:03d}|>" for i in range(N_SPECIAL - len(_NAMED))]
assert len(SPECIAL_TOKENS) == N_SPECIAL and len(set(SPECIAL_TOKENS)) == N_SPECIAL

def _bytes_to_unicode():
  # GPT-2 byte<->char table, needed to read the trainer's merges back as raw bytes
  bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return dict(zip(bs, map(chr, cs)))

def train_ranks(texts, vocab_size=32768, slack=64):
  """Train byte-level BPE, return {bytes: rank} with exactly vocab_size - N_SPECIAL entries."""

  from tokenizers import Tokenizer, models, trainers, pre_tokenizers, Regex

  n_base = vocab_size - N_SPECIAL
  tok = Tokenizer(models.BPE())
  tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
  ])

  # Train a little past target: duplicate byte strings get skipped below, and a
  # prefix of a merge list is still a valid BPE, so we can cut to the exact size.

  trainer = trainers.BpeTrainer(
    vocab_size=n_base + slack,
    min_frequency=2,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=[],
    show_progress=True,
  )
  tok.train_from_iterator(texts, trainer)

  merges = json.loads(tok.to_str())["model"]["merges"]
  u2b = {c: b for b, c in _bytes_to_unicode().items()}
  to_bytes = lambda s: bytes(u2b[c] for c in s)

  # Rank = merge order, which is exactly what tiktoken's BPE needs.
  ranks = {bytes([i]): i for i in range(256)}
  for m in merges:
    a, b = m.split(" ") if isinstance(m, str) else m
    piece = to_bytes(a) + to_bytes(b)
    if piece in ranks:
      continue
    ranks[piece] = len(ranks)
    if len(ranks) == n_base:
      break
  if len(ranks) < n_base:
    raise ValueError(f"only {len(ranks)} tokens learned, need {n_base}: use more training text")
  return ranks

class AvaTokenizer:
  def __init__(self, mergeable_ranks):
    self.n_base = len(mergeable_ranks)
    self._ranks = mergeable_ranks
    specials = {name: self.n_base + i for i, name in enumerate(SPECIAL_TOKENS)}
    self.vocab_size = self.n_base + N_SPECIAL
    self.enc = tiktoken.Encoding(
      name="ava",
      pat_str=SPLIT_PATTERN,
      mergeable_ranks=mergeable_ranks,
      special_tokens=specials,
      explicit_n_vocab=self.vocab_size,
    )
    self._specials = specials

  @property
  def pad_id(self): return self._specials["<|pad|>"]

  @property
  def eot_id(self): return self._specials["<|endoftext|>"]

  def special(self, name: str) -> int:
    return self._specials[name]

  def encode(self, text: str):
    # ordinary only: control tokens in raw text are never parsed, so data can't inject them
    return self.enc.encode_ordinary(text)

  def encode_doc(self, text: str):
    return self.encode(text) + [self.eot_id]

  def encode_batch(self, texts, num_threads: int = 8):
    out = self.enc.encode_ordinary_batch(texts, num_threads=num_threads)
    return [ids + [self.eot_id] for ids in out]

  def decode(self, ids):
    return self.enc.decode(list(ids))

  def save(self, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ranks.tiktoken"), "wb") as f:
      for tok, rank in sorted(self._ranks.items(), key=lambda kv: kv[1]):
        f.write(base64.b64encode(tok) + b" " + str(rank).encode() + b"\n")

  @classmethod
  def load(cls, out_dir: str):
    ranks = {}
    with open(os.path.join(out_dir, "ranks.tiktoken"), "rb") as f:
      for line in f:
        tok, rank = line.split()
        ranks[base64.b64decode(tok)] = int(rank)
    return cls(ranks)