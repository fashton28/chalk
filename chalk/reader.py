"""Check what a drawing says with independent handwriting readers: TexTeller for math and TrOCR for English."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, VisionEncoderDecoderModel

from chalk.ink import Strokes
from chalk.render import render

MODEL = "OleehyO/TexTeller"
REVISION = "7b96df06b9d81cdb129c3bef68b7250bc3e2b0ea"
SIDE = 448  # the picture size TexTeller was trained on, with its brightness statistics below
MEAN, SPREAD = 0.9545467, 0.15394445


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def picture(strokes: Strokes) -> np.ndarray:
    """The drawing as TexTeller expects it: longer side 448, constant line width, padded right and below."""
    longest = max(float(np.ptp(np.concatenate(strokes), axis=0).max()), 40.0)
    border, width = 0.07 * longest, 0.007 * longest
    zoom = SIDE / (longest + 2 * border)
    image = render(strokes, zoom=zoom, width=width, border=border, color=(0, 0, 0)).convert("L")
    image.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    page = np.zeros((SIDE, SIDE), dtype=np.float32)
    page[: image.height, : image.width] = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / SPREAD
    return page


class Reader:
    def __init__(self, device: str | None = None):
        self.device = device or best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = VisionEncoderDecoderModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def read(self, drawings: list[Strokes], batch: int = 16) -> list[str]:
        """What each drawing says. An empty drawing says nothing."""
        answers = [""] * len(drawings)
        inked = [i for i, strokes in enumerate(drawings) if strokes]
        for start in range(0, len(inked), batch):
            chunk = inked[start : start + batch]
            pages = torch.from_numpy(np.stack([picture(drawings[i]) for i in chunk]))[:, None]
            output = self.model.generate(
                pixel_values=pages.to(self.device, self.model.dtype), max_new_tokens=200, do_sample=False, num_beams=1
            )
            for i, text in zip(chunk, self.tokenizer.batch_decode(output, skip_special_tokens=True), strict=True):
                answers[i] = text.strip().removeprefix(r"\[").removesuffix(r"\]").strip()
        return answers


class TextReader:
    """TrOCR, which reads one line of English handwriting. It comes in two sizes, which make different mistakes."""

    BASE = ("microsoft/trocr-base-handwritten", "eaacaf452b06415df8f10bb6fad3a4c11e609406")
    LARGE = ("microsoft/trocr-large-handwritten", "e68501f437cd2587ae5d68ee457964cac824ddee")
    SIDE = 384

    def __init__(self, model: tuple[str, str] = BASE, device: str | None = None, half: bool = False):
        """``half`` precision is several times faster on a graphics chip, and slightly less exact."""
        name, revision = model
        self.device = device or best_device()
        dtype = torch.float16 if half and self.device != "cpu" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = VisionEncoderDecoderModel.from_pretrained(name, revision=revision, dtype=dtype)
        self.model.to(self.device).eval()

    def picture(self, strokes: Strokes) -> np.ndarray:
        # TrOCR was trained on lines squashed into a square, so the shape of the picture is deliberately not kept.
        image = render(strokes, zoom=1.0, width=4, border=15, color=(0, 0, 0))
        image = image.resize((self.SIDE, self.SIDE), Image.Resampling.BILINEAR)
        return (np.asarray(image, dtype=np.float32) / 127.5 - 1).transpose(2, 0, 1)

    @torch.inference_mode()
    def read(self, drawings: list[Strokes], batch: int = 16) -> list[str]:
        answers = [""] * len(drawings)
        inked = [i for i, strokes in enumerate(drawings) if strokes]
        for start in range(0, len(inked), batch):
            chunk = inked[start : start + batch]
            pages = torch.from_numpy(np.stack([self.picture(drawings[i]) for i in chunk]))
            pages = pages.to(self.device, self.model.dtype)
            output = self.model.generate(pixel_values=pages, max_new_tokens=64, do_sample=False, num_beams=1)
            for i, text in zip(chunk, self.tokenizer.batch_decode(output, skip_special_tokens=True), strict=True):
                answers[i] = text.strip()
        return answers

    @torch.inference_mode()
    def surprise(self, drawings: list[Strokes], text: str, batch: int = 16) -> list[float]:
        """How unlikely the reader finds it that each drawing says ``text``. Lower is easier to read.

        Finer than comparing what it reads: it can rank two drawings that are both read correctly.
        """
        wanted = [*self.tokenizer(text, add_special_tokens=False).input_ids, self.tokenizer.eos_token_id]
        given = [self.model.generation_config.decoder_start_token_id, *wanted[:-1]]
        wanted, given = (torch.tensor([ids], device=self.device) for ids in (wanted, given))
        scores = []
        for start in range(0, len(drawings), batch):
            pages = np.stack([self.picture(d) for d in drawings[start : start + batch]])
            output = self.model(
                pixel_values=torch.from_numpy(pages).to(self.device, self.model.dtype),
                decoder_input_ids=given.expand(len(pages), -1),
            )
            chances = output.logits.float().log_softmax(-1)
            scores += (-chances.gather(-1, wanted.expand(len(pages), -1)[..., None])[..., 0].sum(1)).tolist()
        return scores
