<p align="center"><img src="assets/icon.svg" width="64" height="64" alt=""></p>
<h1 align="center">chalk</h1>
<p align="center">Type words and math. Get them back in someone's handwriting, one pen stroke at a time.</p>
<p align="center"><img src="assets/example.svg" width="760" alt="Handwriting: Hello! I turn words and math into handwriting. Below it, the Gaussian integral."></p>

chalk fine-tunes [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a small language model, to write as pen strokes.
Show it a few samples of a person's writing and it carries on in their hand, with no training for that person.
This repository is the engine: the stroke format, the training, and the code that turns text into strokes.

**Contents:** [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Train it yourself](#train-it-yourself) · [Code map](#code-map) · [Limits](#limits) · [Credits and licences](#credits-and-licences)

## How it works

```mermaid
flowchart TD
    you([Text and math])
    question([A question])
    writer[Writer<br/>joins pieces, picks the clearest attempt]
    bank[(Saved words<br/>and pieces)]
    tutor[Inkling 2 Mini<br/>answers questions]
    hand[Inkling 2 Mini + LoRA<br/>writes pen strokes]
    strokes([Pen strokes, in order])

    question --> tutor -->|answer as text| writer
    you --> writer
    writer <--> bank
    writer <-->|samples and new text,<br/>up to 16 attempts| hand
    writer --> strokes

    classDef local fill:#e8edff,stroke:#1d3fa8,color:#1d2733
    classDef remote fill:#fff1d6,stroke:#b7791f,color:#1d2733
    class writer,bank local
    class tutor,hand remote
```

The two language models, in yellow, run on [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/).
Everything in blue runs on your computer.

### 1. Strokes become text

A language model reads and writes tokens, so handwriting has to become tokens too.
Each stroke is one line, and each point on it is six digits: three for x and three for y, on a 1000 by 1000 page.

```text
312405318460325512     one stroke through (312, 405), (318, 460) and (325, 512)
298431341428           the next stroke, after the pen lifts
```

Inkling reads three digits as a single token, so a point costs exactly two.
Points that barely change the shape are dropped first.
The order of strokes and points is kept, so the writing can be replayed like a pen.

### 2. The model learns to continue a hand

Each training example holds several phrases by the **same person**.
The best way to predict the next phrase is to match the ones before it, so the model learns to imitate.

```mermaid
flowchart LR
    a[Phrase 1<br/>+ strokes] --> b[Phrase 2<br/>+ strokes] --> c[Phrase 3<br/>+ strokes] --> d[New text] --> e[[Strokes in<br/>the same hand]]
```

Training is done in three runs, each starting from the one before.
All of them train a rank 32 LoRA adapter and leave the original model unchanged.

| Run | Steps | What it adds |
|---|---:|---|
| `trial` | 500 | Writing and reading math |
| `style` | 350 | English, and copying a person's style |
| `big` | 2,500 | Everything together, remixed phrases, and ordinary questions to keep its other skills |

### 3. Text is written word by word

Single attempts are often misspelled, and the model takes six seconds or more to answer.
So the writer asks for as little as possible, and checks what it gets.

```mermaid
flowchart TD
    w[Next word] --> k([Saved already?])
    k -->|yes| pen[Its strokes]
    k -->|no| p([Can it be joined from saved pieces?])
    p -->|yes| j[Join them<br/>about 0.2 s] --> s[Save it] --> pen
    p -->|no: new math,<br/>unusual characters| m[Ask the model<br/>for up to 16 attempts] --> r[Readers pick<br/>the clearest] --> s
```

- **Pieces** are 2,038 fragments of one to three characters, such as `Fa` + `bi` + `an`, written in advance for each hand. Together they can spell any number, and any word without accents.
- **Readers** are three small models: two versions of TrOCR for words, and TexTeller for math and numbers. They put the attempts in order, clearest first.
- **Every word comes in up to five versions.** `Writer.prefer` remembers which one you like best.

### 4. Questions go to a second model

`Tutor` sends a question to Inkling 2 Mini as it was *before* our training, and gives it time to think.
Its answer is plain text with math between dollar signs, which can be written like any other text.
Learning to handwrite cost our own model some of its math, so each model does what it is best at.

## Results

| Test | chalk | For comparison |
|---|---:|---:|
| Math read back exactly, 200 unseen expressions | 78.5% | 82% for real handwriting |
| Letters read wrongly, English in 17 unseen hands | 19.3% | 19.1% for real handwriting |
| Picks the true writer out of 16, unseen hands (`style` run) | 97% | 6% by guessing |
| Math questions answered correctly, out of 80 | 79 | 62 if our own model answers |

The first two rows are single attempts, read by a model that also makes mistakes on real handwriting.
That is why the comparison matters more than the number itself.
The questions in the last row are public, so the model may have seen some of them before.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a [Tinker](https://tinker-console.thinkingmachines.ai) API key.

```bash
uv sync
cp .env.example .env          # then add your Tinker API key
```

Then write something from Python:

```python
from chalk.answer import Tutor
from chalk.write import Writer, split

writer = Writer()
hand = next(iter(writer.hands.values()))   # yours, if you added it

for word in writer.write(hand, split("The area is $\pi r^2$."), count=16):
    print(word["index"], word["options"][0])   # strokes of the best version, as [x, y] points

print(Tutor().answer("How do I find the slope of a line?"))
```

Words arrive as soon as they are ready, so use `index` to put them in order.
Each starts at x = 0 and stands on the line y = 0, and `hand.gaps` has the person's usual spaces between words.

This needs a trained model in `runs/big` and at least one hand in `data/`, and neither is in this repository.
[Train it yourself](#train-it-yourself) makes both.

### Add your handwriting

```bash
uv run python -m chalk.collect   # open the link it prints on an iPad on the same Wi-Fi
uv run python -m chalk.warm      # write your pieces and common words in advance, about 50 minutes
```

Your samples are saved to `data/mine/`, which git ignores.
Without `warm` everything still works, but new words have to wait for the model.
Use `--hand all --first 100` to prepare the other hands too.

## Train it yourself

Download [MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) to `data/mathwriting-2024.tgz` and [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) to `data/brush-download/brush.zip`.
Training uses Tinker's free tier unless you add `--paid`.

```bash
# Prepare the data
uv run python -m chalk.prepare
uv run python -m chalk.brush
uv run python -m chalk.chat

# Train, each run starting from the one before
uv run python -m chalk.train --run trial
uv run python -m chalk.train --run style --task style --start-from trial --steps 350 --batch 8 \
  --read-share 0 --learning-rate 3e-4
uv run python -m chalk.train --run big --task style --start-from style --steps 2500 --batch 20 \
  --read-share 0.3 --remix-share 0.5 --chat 2 --save-every 250

# Score it on expressions and writers it has never seen
uv run python -m chalk.evaluate --run big
uv run python -m chalk.evaluate_hands --run big
```

The big run took about four and a half hours.
Runs save checkpoints and carry on from the last one if they are interrupted.

<details>
<summary><b>Check the pipeline first, with a 15-minute test</b></summary>

This trains on the same 50 drawings until the model can reproduce them, which fails if anything in the chain is broken.

```bash
mkdir -p data/mathwriting-excerpt
curl -fL https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz \
  | tar xz -C data/mathwriting-excerpt --strip-components=1
uv run python -m chalk.memorise --dry-run   # build the training data only, no account needed
uv run python -m chalk.memorise
```

</details>

<details>
<summary><b>Train on your own handwriting</b></summary>

```bash
uv run python -m chalk.train --run mine --task style --start-from big --steps 200 --hands 5 --mine 3 --batch 6 \
  --read-share 0.2 --remix-share 0.5 --chat 1 --learning-rate 2e-4 --save-every 50
uv run python -m chalk.evaluate_mine --run big --run mine:50 --run mine
```

With only 32 phrases to train on, this memorised them and made new writing slightly worse.
Showing the samples to the general model, as the writer does, works better until there are many more.

</details>

## Code map

| Where | What |
|---|---|
| [`chalk/ink.py`](chalk/ink.py) | Strokes to text and back |
| [`chalk/model.py`](chalk/model.py) | Prompts, training examples and calls to Tinker |
| [`chalk/train.py`](chalk/train.py) | Every training run |
| [`chalk/write.py`](chalk/write.py) | Text to handwriting: asks, ranks and joins |
| [`chalk/pieces.py`](chalk/pieces.py), [`chalk/bank.py`](chalk/bank.py) | Cutting words into pieces, and keeping what was written |
| [`chalk/reader.py`](chalk/reader.py) | The handwriting readers |
| [`chalk/answer.py`](chalk/answer.py) | Answers to questions |
| [`lists/`](lists) | The pieces, common words and BRUSH writers that are used |
| [`chalk/collect.py`](chalk/collect.py), [`collect/`](collect) | The iPad page for samples |
| [`benchmark/`](benchmark/README.md) | Fixed prompts and how results are judged |
| [`site/`](site/index.html) | An explainer for newcomers, with a glossary and an encoder you can try |

`data/` and `runs/` hold samples, saved words and training records.
Git ignores both, so back them up yourself.

```bash
uv run pytest
uv run ruff check .
```

## Limits

- **New math** takes 10 to 20 seconds, because its layout cannot be joined from pieces.
- **Joined-up hands** are harder to read, and joins between pieces sometimes show.
- **Answers and spelling can be wrong.** Check anything that matters.
- **Privacy.** Questions, math, words that cannot be joined and some handwriting samples are sent to Tinker.
- **Consent.** Only add someone's handwriting if they agree to it.

## Credits and licences

The stroke format and the training recipe build on [inkling-mathhandwriting](https://github.com/pythonomar22/inkling-mathhandwriting), and [PenGPT](https://github.com/greydanus/pengpt) was a second starting point.
chalk adds copying a person's hand, everyday English, reusable pieces and answers.

**Non-commercial use only.**
[MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting) is CC BY-NC-SA 4.0.
[BRUSH](https://github.com/brownvc/decoupled-style-descriptors) is for non-commercial use, and so is any model trained on it.
The questions that keep the model's other skills are from [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC BY-SA 3.0.
