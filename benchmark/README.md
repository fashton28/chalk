# The final benchmark

Type a prompt, and the model writes it in handwriting.
[prompts.json](prompts.json) holds the fixed prompts, so that every version of the model is compared on the same test.

## Rules

- These prompts are never used for training, and neither are near copies of them.
- The model sees the prompt and a few samples of the person's handwriting, and nothing else.
- Each prompt is written three times with fixed seeds, and every attempt is kept and counted. Nothing is hand-picked.

## What counts as good

1. **Correct.** A separate handwriting reader reads the prompt back from the picture. The same reader is scored on real handwriting too, because no reader is perfect.
2. **Looks like the person.** The writer is shown real and generated samples in random order and says which are theirs. The closer to guessing, the better.
3. **Laid out well.** Long prompts wrap onto level, evenly spaced lines without running off the page.
