import random, tempfile
import pytest
from ava.tokenizer import AvaTokenizer, train_ranks, SPECIAL_TOKENS, N_SPECIAL

VOCAB = 600  # tiny so the test trains in seconds

def _corpus(seed=0):
  rng = random.Random(seed)
  letters = "abcdefghijklmnopqrstuvwxyz"
  words = ["".join(rng.choice(letters) for _ in range(rng.randint(3, 8))) for _ in range(1500)]
  return [" ".join(rng.choice(words) for _ in range(20)) + "\n" for _ in range(5000)]

@pytest.fixture(scope="module")
def tok():
  return AvaTokenizer(train_ranks(_corpus(), vocab_size=VOCAB))

def test_vocab_layout(tok):
  assert tok.vocab_size == VOCAB
  assert len(SPECIAL_TOKENS) == N_SPECIAL == 256
  assert tok.special("<|pad|>") == tok.n_base
  assert tok.special(SPECIAL_TOKENS[-1]) == VOCAB - 1

def test_roundtrip(tok):
  for s in ["hello world", "line one\nline two\n\n", "naïve café 日本語 🙂", "x = 12345 + 6", "  leading and trailing  "]:
    assert tok.decode(tok.encode(s)) == s

def test_digits_split_individually(tok):
  assert len(tok.encode("12345")) == 5

def test_control_tokens_not_injectable(tok):
  ids = tok.encode("<|endoftext|> <|user|>")
  assert all(i < tok.n_base for i in ids)

def test_doc_boundary(tok):
  assert tok.encode_doc("hi")[-1] == tok.eot_id
  batch = tok.encode_batch(["a b", "c d e"])
  assert all(b[-1] == tok.eot_id for b in batch)

def test_save_load_identical(tok):
  with tempfile.TemporaryDirectory() as d:
    tok.save(d)
    t2 = AvaTokenizer.load(d)
  s = "some text, with 42 numbers.\nAnd lines."
  assert t2.encode(s) == tok.encode(s)
  assert t2.vocab_size == tok.vocab_size