# AVA

![ava](https://liketowatchblog.files.wordpress.com/2015/10/ex-machina-ava-dress.jpg)

## Introduction

Building Ava from Ex-Machina using a language model paired with an audio engine to generate speech, along with a vision model capable of understanding human emotions and expressions. The plan is to use MoE to generate and understand speech, and vision models to identify and see physical things.

Older trained models (the first, now-retired prototype) can be downloaded from: [huggingface/ava](https://huggingface.co/shivendrra/ava)

## Status

The project is being rebuilt from scratch in phases. Currently in **Phase 1: core language model**.

- Done: config + parameter counting, tokenizer, data pipeline
- In progress: model (MoE transformer), then training loop, dense baseline, pilot runs, main run
- Later phases: persistent memory, reflex + affect, senses/voice, cloud loop, adapting an open pretrained model

## Call for sponser/donations

This is supposed to be a big experimental project, trying to fuse two different types of data- audio & text togther while making the model feel like interacting to a sentient being.

It needs to train different kinds of model- vision, audio & language (at-least 3 for now) & I've no source of income to fund compute units for this project. If you are interested in this project & rich, feel free to sponser this.

Just add an Issue with tag `sponser` with your contact info or mail me at: shivharsh44@gmail.com

## Language Model

A decoder-only MoE transformer built for conversation quality over benchmarks:

- Grouped-query attention with QK-norm and RoPE, flash attention through PyTorch SDPA
- Fine-grained MoE feed-forward layers: 16 routed experts (top-2) plus 1 always-on shared expert, first layer dense
- ~128M active / ~441M total parameters, 20 layers, 2048 context
- Custom 32,768-token BPE tokenizer served through tiktoken, with 256 reserved special tokens for memory, affect and sensory inputs
- Planned training on 5-10B tokens, compared against a dense baseline of equal active parameters

Hooks for memory slots, an affect vector and hidden-state export are built in (inactive in Phase 1) so later phases don't need an architecture change.

## Repository layout

```
ava/          package: config, tokenizer, data, model/, train, evaluate, generate
scripts/      thin CLI entry points (train tokenizer, prepare data, train, eval)
tests/        one test file per module
legacy/       the original prototype files, kept for reference only
```

## Setup

```
pip install -e .
python -m pytest tests/ -v
```

Note: `tokenizers` must be the 0.x line (`>=0.21,<1`); 1.0.0 is a different package and breaks tokenizer training. Large artifacts (tokenizer, shards, checkpoints) live outside the repo in the folder set by the `AVA_STORE` environment variable.

## Contribution

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

MIT