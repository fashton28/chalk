<img src="assets/icon.svg" width="64" height="64" alt="">

# chalk

Teaches [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to write in anyone's handwriting.
Pen strokes become text, and the model is fine-tuned on that text with [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/).

New to this? Open [site/index.html](site/index.html) in a browser.
It explains the architecture, the plan and every term, and lets you try the encoder.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your Tinker API key
```

The memorisation check uses the small MathWriting sample.

```bash
mkdir -p data/mathwriting-excerpt
curl -fL https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz \
  | tar xz -C data/mathwriting-excerpt --strip-components=1
```

## The goal

Type a prompt and get it back in handwriting.
[benchmark/](benchmark/README.md) has the fixed prompts and how results are judged.

## Step 1: check the pipeline

```bash
uv run python -m chalk.memorise --dry-run   # build the training data only, no account needed
uv run python -m chalk.memorise             # memorise 50 drawings on Tinker's free tier
```

Results go to `runs/`.

## Step 2: learn to copy a hand

```bash
uv run python -m chalk.prepare                    # encode the full MathWriting archive
uv run python -m chalk.train --run trial          # learn to write
uv run python -m chalk.evaluate --run trial       # score it on unseen expressions
uv run python -m chalk.brush                      # prepare BRUSH, 170 writers
uv run python -m chalk.train --run style --task style --start-from trial
uv run python -m chalk.evaluate_hands --run style # score it on unseen writers
uv run python -m chalk.chat                       # ordinary questions, so other skills are kept
```

Then the big run on everything, which is the model the studio uses.

```bash
uv run python -m chalk.train --run big --task style --start-from style --steps 2500 --batch 20 --read-share 0.3 \
  --remix-share 0.5 --chat 2 --save-every 250
```

The archives go in `data/mathwriting-2024.tgz` and `data/brush-download/brush.zip`.

## Collect your own handwriting

```bash
uv run python -m chalk.collect
```

Open the link it prints on an iPad on the same Wi-Fi.
Your writing is saved to `data/mine/` on this computer.

## Write by hand

```bash
uv run python -m chalk.studio
```

This opens a page in your browser where you type something and get it back in handwriting.
Choose your own hand, or one of 12 people from BRUSH that the model learned from ([studio/hands.json](studio/hands.json)).
Put math between dollar signs.
Click any word to swap it for another version, and it will be used from then on.
The page only works on this computer, but words are sent to Tinker as you type them, because the model runs there.

Every word is kept in `data/words/` once it is written, so it appears at once the next time.
To write the most common words in advance:

```bash
uv run python -m chalk.warm                       # your hand, 428 words and marks
uv run python -m chalk.warm --hand all --first 100
```

## Train on your own handwriting

```bash
uv run python -m chalk.train --run mine --task style --start-from big --steps 200 --hands 5 --mine 3 --batch 6 \
  --read-share 0.2 --remix-share 0.5 --chat 1 --learning-rate 2e-4 --save-every 50
uv run python -m chalk.evaluate_mine --run big --run mine:50 --run mine
```

With only 32 phrases to train on, this memorised them and made new writing slightly worse.
Showing the samples to the general model, as the studio does, works better until there are many more.

## Tests

```bash
uv run pytest
uv run ruff check .
```

## Data licence

[MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) is CC BY-NC-SA 4.0.
[BRUSH](https://github.com/brownvc/decoupled-style-descriptors) is for non-commercial use only, and so is any model trained on it.
