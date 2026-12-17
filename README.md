<div style="width: 100%;">
  <img src="figs/title.png" style="width: 100%;" alt="sotopia"></img>
</div>

<h1 align="center">Sotopia: an Open-ended Social Learning Environment</h1>

<div align="center">

[![pypi](https://img.shields.io/pypi/v/sotopia.svg)](https://pypi.python.org/pypi/sotopia)
[![versions](https://img.shields.io/pypi/pyversions/sotopia.svg)](https://github.com/sotopia/sotopia)
[![CI](https://img.shields.io/github/actions/workflow/status/sotopia-lab/sotopia/tests.yml?branch=main&logo=github&label=CI)](https://github.com/sotopia-lab/sotopia/actions?query=branch%3Amain)
[![codecov](https://codecov.io/github/sotopia-lab/sotopia/graph/badge.svg?token=00LRQFX0QR)](https://codecov.io/github/sotopia-lab/sotopia)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14hJOfzpA37PRUzdlFgiqVzUGIhhngqnz?usp=sharing)

[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://www.sotopia.world/projects/sotopia)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/abs/2310.11667)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97-Sotopia%20Dataset-yellow)](https://huggingface.co/datasets/cmu-lti/sotopia)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97-Sotopia%20Demo-orange)](https://demo.sotopia.world)



</div>

## News

* [05/2024] Sotopia was presented at ICLR 2024 as a spotlight ⭐!


## Introduction

Sotopia is an open-ended social learning environment that allows agents to interact with each other and the environment. The environment is designed to be a platform for evaluating and faciliating social intelligence in language agents. The environment is designed to be open-ended, meaning that the environment can be easily extended to include new environments and new agents. The environment is also designed to be scalable, meaning that the environment can be easily scaled to include a large number of agents and environments.


```bibtex
@inproceedings{zhou2024sotopia,
  title = {SOTOPIA: Interactive Evaluation for Social Intelligence in Language Agents},
  author = {Zhou*, Xuhui and Zhu*, Hao and Mathur, Leena and Zhang, Ruohong and Qi, Zhengyang and Yu, Haofei and Morency, Louis-Philippe and Bisk, Yonatan and Fried, Daniel and Neubig, Graham and Sap, Maarten},
  journal = {ICLR},
  year = {2024},
  url = {https://openreview.net/forum?id=mM7VurbA4r},
}
```

## DialTom and ToMATO evaluation

This branch adds gold-script theory-of-mind scoring on top of Sotopia. The model reads the original dialogue and answers the labeled multiple-choice question. It does not rewrite the conversation. A second script then asks for the next utterance, with the correct mental-state statement shown in that method's format.

| Dataset | Questions | Next utterance |
|---|---|---|
| DialTom: ESC, MI, PFG | `eval_dialtom_tom.py` | `eval_dialtom_next_uttrance.py` |
| ToMATO: false belief, first order, second order | `eval_tomato_tom.py` | `eval_tomato_next_uttrance.py` |

Methods are `basic`, `cot`, `tom_coach`, and `tom_belief`. Dialogue files live in `data/`. Scores are written under `outputs/`, which stays on the machine that ran the eval and is not part of the git history. `eval_counsel_tom.py` and `eval_next_uttrance_tom.py` still launch the DialTom scripts.

Browse the dialogues without an API call:

```bash
python DialTom_visualizer.py
python ToMATo_visualizer.py
```

### Run on a GPU server

The quiz calls the NVIDIA API. The next-utterance score also embeds both lines locally with MiniLM, which uses the locked PyTorch build and does not need a GPU. Install [uv](https://docs.astral.sh/uv/), then from a fresh clone:

```bash
git clone <your-github-repo-url> sotopia
cd sotopia
git checkout sotopia-tom
uv sync --extra examples
```

Create a `.env` in the repo root. That file is gitignored.

```bash
cat > .env << EOF
OPENAI_API_KEY=your_openai_key_here
NVIDIA_API_KEY=your_nvidia_key_here
SOTOPIA_STORAGE_BACKEND=local
EOF
```

Smoke test, 10 dialogues from each ToMATO file:

```bash
uv run --no-dev --env-file .env --with openai \
  python eval_tomato_tom.py --limit 10 --resume \
  --model nvidia/nemotron-3.5-lightning-30b-a3b

uv run --no-dev --extra examples --env-file .env --with openai \
  python eval_tomato_next_uttrance.py --limit 10 --resume \
  --out-dir outputs/tomato \
  --model nvidia/nemotron-3.5-lightning-30b-a3b
```

Omit `--limit` to score every dialogue. DialTom uses the same flags with `eval_dialtom_tom.py` and `eval_dialtom_next_uttrance.py`. Its finished files belong in `outputs/counsel_tom`.

## Get started

### Install locally
We recommend using a virtual environment, e.g. with uv: `pip install uv; uv sync --all-extras`.

> [!NOTE]
> You can of course use any other package manager to install the dependencies (e.g. pip, conda, etc.). But we strongly recommend using uv, especially for the development of Sotopia.


Then:
`uv run sotopia install`

### Storage Backend Options

Sotopia supports two storage backends:

1. **Redis (default)** - Recommended for production use
   - Requires Redis server running
   - We recommend using Docker: `docker run -d -p 6379:6379 redis/redis-stack-server:latest`
   - Set via: `export SOTOPIA_STORAGE_BACKEND=redis` (or leave unset)

2. **Local JSON** - Simpler setup for development/testing
   - No external dependencies required
   - Stores data in `~/.sotopia/data/`
   - Set via: `export SOTOPIA_STORAGE_BACKEND=local`
   - **Note**: Experimental framework features require Redis

> [!WARNING]
> For Redis setup, we recommend using Docker. Other installation methods have been shown to be error-prone.

### Environment Variables

Sotopia uses environment variables for configuration. The recommended way to set them is using a `.env` file in the project root:

```bash
# Create a .env file
cat > .env << EOF
# Required for the original Sotopia simulations
OPENAI_API_KEY=your_openai_key_here

# Required for the DialTom and ToMATO eval scripts
NVIDIA_API_KEY=your_nvidia_key_here

# Storage backend: "redis" (default) or "local"
SOTOPIA_STORAGE_BACKEND=local

# Redis connection (only needed if using Redis backend)
# REDIS_OM_URL=redis://localhost:6379
EOF
```

**Environment Variables:**
- `OPENAI_API_KEY` (required for Sotopia simulations): Your OpenAI API key
- `NVIDIA_API_KEY` (required for DialTom and ToMATO evals): Key for `https://integrate.api.nvidia.com/v1`
- `SOTOPIA_STORAGE_BACKEND` (optional): Storage backend - `"redis"` (default) or `"local"`
- `REDIS_OM_URL` (optional): Redis connection string (default: `"redis://localhost:6379"`)

**Loading Environment Variables:**

With `uv`:
```bash
# Option 1: Use --env-file flag
uv run --env-file .env python examples/minimalist_demo.py

# Option 2: Export manually
export $(cat .env | xargs) && uv run python examples/minimalist_demo.py
```

With other tools (pip, conda):
```bash
# Export variables before running
export $(cat .env | xargs)
python examples/minimalist_demo.py
```

> [!NOTE]
> `uv` does not automatically load `.env` files. Use the `--env-file` flag or export variables manually.

## Easy Sample Server
You can view an episode demo with default parameters with the following:
```python
import asyncio
from sotopia.samplers import UniformSampler
from sotopia.server import run_async_server

asyncio.run(
    run_async_server(
        model_dict={
            "env": "gpt-4",
            "agent1": "gpt-4o-mini",
            "agent2": "gpt-4o-mini",
        },
        sampler=UniformSampler(),
    )
)
```
> [!WARNING]
> You won't be able to run the server locally if you don't have any datasets installed.

or run
```bash
python examples/minimalist_demo.py
```

## Help

> [!IMPORTANT]
> If you are trying to develop on top of Sotopia, we highly recommend to follow the [development guide](https://docs.sotopia.world/contribution/contribution), but cross-reference with this README for latest changes as the documentation may be outdated.
