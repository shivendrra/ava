import os, random
import numpy as np
import pytest
from ava.tokenizer import AvaTokenizer, train_ranks
from ava.data import Deduper, FilterConfig, ListSource, ShardLoader, build, looks_english, passes

VOCAB = 600

def _pool(rng, n=500):
  letters = "abcdefghijklmnopqrstuvwxyz"
  return ["".join(rng.choice(letters) for _ in range(rng.randint(3, 8))) for _ in range(n)]

def _docs(n, seed, words=60):
  rng = random.Random(seed)
  pool = _pool(random.Random(0))
  return [" ".join(rng.choice(pool) for _ in range(words)) for _ in range(n)]

@pytest.fixture(scope="module")
def tok():
  rng = random.Random(1)
  pool = _pool(rng, 1500)
  corpus = [" ".join(rng.choice(pool) for _ in range(20)) + "\n" for _ in range(5000)]
  return AvaTokenizer(train_ranks(corpus, vocab_size=VOCAB))

LOOSE = {
  "text": FilterConfig(50, 10_000, False),
  "dialogue": FilterConfig(20, 10_000, False),
  "code": FilterConfig(50, 10_000, False),
}

def test_filters():
  en = "The cat sat on the mat and it was a day that we had in the town. " * 10
  assert looks_english(en) and passes(en, FilterConfig())
  assert not looks_english("Привет мир, это совсем не английский текст. " * 20)
  assert not passes("short", FilterConfig())

def test_dedupe_exact_and_near():
  base = _docs(1, seed=5, words=300)[0]
  words = base.split()
  words[150] = "zzzzzz"
  near = " ".join(words)
  other = _docs(1, seed=6, words=300)[0]
  d = Deduper()
  assert d.check(base)[0] == "ok"
  assert d.check(base)[0] == "exact"
  assert d.check(near)[0] == "near"
  assert d.check(other)[0] == "ok"

def test_loader_batch_decodes_to_source(tok, tmp_path):
  docs = _docs(40, seed=2)
  stream = np.concatenate([np.asarray(tok.encode_doc(d), dtype=np.uint16) for d in docs])
  stream.tofile(tmp_path / "train_00000.bin")
  full = "".join(d + "<|endoftext|>" for d in docs)
  loader = ShardLoader(str(tmp_path), "train", seq_len=32, shuffle=False)
  x, y = loader.get_batch(0, 2)
  assert x.shape == (2, 32) and y.shape == (2, 32)
  assert full.startswith(tok.decode(x[0].tolist()))
  assert tok.decode(x[1].tolist()) in full
  assert (x[:, 1:] == y[:, :-1]).all()

def test_loader_is_deterministic_per_step(tok, tmp_path):
  docs = _docs(40, seed=3)
  np.concatenate([np.asarray(tok.encode_doc(d), dtype=np.uint16) for d in docs]).tofile(tmp_path / "train_00000.bin")
  a = ShardLoader(str(tmp_path), "train", seq_len=32, seed=7).get_batch(3, 4)
  b = ShardLoader(str(tmp_path), "train", seq_len=32, seed=7).get_batch(3, 4)
  assert (a[0] == b[0]).all()

def _sources():
  chat = [[{"role": "user", "content": u}, {"role": "assistant", "content": a}] for u, a in zip(_docs(300, 11, 20), _docs(300, 12, 30))]

  return [
    ListSource("web", 0.7, _docs(400, seed=21)),
    ListSource("dialogue", 0.3, chat, kind="dialogue"),
  ]

def _run(tok, out):
  return build(_sources(), tok, str(out), total_tokens=20_000, shard_tokens=5_000, val_tokens=2_000, val_per_mille=100, filters=LOOSE, expected_vocab=VOCAB)

def test_build_end_to_end_and_resume(tok, tmp_path):
  state = _run(tok, tmp_path)
  assert len(state["shards"]) >= 2
  assert state["tokens"]["web"] >= 14_000 and state["tokens"]["dialogue"] >= 6_000
  on_disk = sum(os.path.getsize(tmp_path / s["file"]) for s in state["shards"])
  assert on_disk == 2 * sum(s["tokens"] for s in state["shards"])
  assert os.path.getsize(tmp_path / "val_general.bin") == 2 * state["val"]["val_general"]
  x, y = ShardLoader(str(tmp_path), "train", seq_len=64).get_batch(0, 4)
  assert x.shape == (4, 64) and int(x.max()) < VOCAB
  # a second run finds the quotas met and must not write anything new
  again = _run(tok, tmp_path)
  assert again["shards"] == state["shards"] and again["consumed"] == state["consumed"]