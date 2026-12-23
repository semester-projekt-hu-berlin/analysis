"""Named entity recognition backends.

Default: Flair `flair/ner-german` (course recommendation, BiLSTM-CRF over Flair
contextual string embeddings, CoNLL-03 German, F1 ~87). A faster BERT alternative and
a no-op backend (gazetteer-only) are available via `--ner`.

All backends take a list of sentence strings and return, per sentence, a list of
(start, end, tag, score) character spans relative to that sentence.
"""

from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)

Span = tuple[int, int, str, float]

BERT_NER_MODEL = "domischwimmbeck/bert-base-german-cased-fine-tuned-ner"
FLAIR_NER_MODEL = "flair/ner-german"
FLAIR_NER_FILE = "pytorch_model.bin"
# Hugging Face commit of each model, so a change on the Hub cannot reach the runs unnoticed (the BERT repo is
# now schwimmbeck/…; the Hub redirects the old name). Change on purpose, together with the model cache
# key in .github/workflows/analyze.yml. FLAIR_NER_MODEL has no verified commit yet, so `--ner flair`
# refuses to load until one is added here.
REVISIONS = {BERT_NER_MODEL: "754708b8dbd7ce046136cdd7e25796d16778fd93"}


class NoNer:
    name = "none"
    version = "none@0"

    def predict(self, sentences: list[str]) -> list[list[Span]]:
        return [[] for _ in sentences]


class FlairNer:
    name = "flair"
    version = "flair-ner-german@1"

    def __init__(self, model: str = FLAIR_NER_MODEL, batch_size: int = 32):
        # The weights are a pickle: fetch them only at a pinned commit, never at whatever `main` is today.
        revision = REVISIONS.get(model)
        if revision is None:
            raise RuntimeError(f"no pinned Hugging Face commit for {model}: add it to REVISIONS in analysis/ner.py")
        from flair.models import SequenceTagger
        from huggingface_hub import hf_hub_download

        t = time.time()
        self.tagger = SequenceTagger.load(hf_hub_download(model, FLAIR_NER_FILE, revision=revision))
        self.batch_size = batch_size
        log.info("loaded NER %s in %.1fs", model, time.time() - t)

    def predict(self, sentences: list[str]) -> list[list[Span]]:
        from flair.data import Sentence

        objs = [Sentence(s) if s.strip() else None for s in sentences]
        todo = [o for o in objs if o is not None and len(o) > 0]
        if todo:
            self.tagger.predict(todo, mini_batch_size=self.batch_size, verbose=False)
        out: list[list[Span]] = []
        for o in objs:
            if o is None or len(o) == 0:
                out.append([])
                continue
            out.append([(sp.start_position, sp.end_position, sp.tag, float(sp.score)) for sp in o.get_spans("ner")])
        return out


class BertNer:
    """Transformer token classifier fine-tuned on GermEval14 (~3x faster than Flair on CPU)."""

    name = "bert"
    version = "bert-germeval-ner@1"

    def __init__(self, model: str = BERT_NER_MODEL, batch_size: int = 32):
        from transformers import pipeline

        self.pipe = pipeline(
            "token-classification",
            model=model,
            revision=REVISIONS.get(model),
            aggregation_strategy="simple",
            device=-1,
        )
        self.batch_size = batch_size
        # same model through ONNX Runtime when it reproduces the PyTorch logits (analysis/onnx_backend.py);
        # the pipeline keeps doing the tokenisation and the grouping of the tags
        from . import onnx_backend

        session = onnx_backend.accelerate(self.pipe.model, self.pipe.tokenizer, model)
        if session is not None:
            self.pipe.model.forward = lambda **enc: (session.logits(enc),)

    def predict(self, sentences: list[str]) -> list[list[Span]]:
        if not sentences:
            return []
        # Each distinct sentence once, shortest first: a batch is padded to its longest sentence,
        # so batches of similar length waste no compute on padding (the spans are the same).
        unique = sorted(dict.fromkeys(sentences), key=len)
        res = self.pipe(unique, batch_size=self.batch_size)
        by_sentence: dict[str, list[Span]] = {}
        for s, r in zip(unique, res, strict=True):
            spans = []
            for x in r:
                tag = x["entity_group"].split("-")[-1].upper()
                tag = {"PERSON": "PER", "LOCATION": "LOC", "OTH": "MISC"}.get(tag, tag)
                spans.append((int(x["start"]), int(x["end"]), tag, float(x["score"])))
            by_sentence[s] = spans
        return [list(by_sentence[s]) for s in sentences]


def load_ner(name: str):
    if name == "flair":
        return FlairNer()
    if name == "bert":
        return BertNer()
    if name == "none":
        return NoNer()
    raise ValueError(f"unknown NER backend {name}")
