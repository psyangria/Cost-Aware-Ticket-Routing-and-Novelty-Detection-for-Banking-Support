"""Two ways to turn a message into numbers: TF-IDF (counts of its own words) and MiniLM (a pretrained meaning vector)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.preprocessing import Normalizer

from . import ROOT, load_config

CACHE = ROOT / "data" / "cache"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def tfidf(kind: str):
    """Unfitted TF-IDF features: 'word' (1-2 words), 'char' (3-5 letters inside words) or 'word+char'. Rows have unit length."""
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)
    parts = {"word": [word], "char": [char], "word+char": [word, char]}[kind]
    return _Unit(make_union(*parts))


class _Unit:
    """Fit a vectoriser and scale its rows to length 1, so a dot product is a cosine similarity."""

    def __init__(self, union):
        self.union, self.scale = union, Normalizer()

    def fit_transform(self, texts):
        return self.scale.fit_transform(self.union.fit_transform(texts)).tocsr()

    def transform(self, texts):
        return self.scale.transform(self.union.transform(texts)).tocsr()


class Encoder:
    """MiniLM sentence vectors, 384 numbers each, unit length. The weights are pinned by revision and hash and never trained here."""

    def __init__(self):
        self.cfg, self._model = load_config("experiment")["encoder"], None

    def folder(self) -> Path:
        """data/encoder if the files are there, otherwise the Hugging Face cache (downloaded once, about 90 MB)."""
        path = ROOT / "data" / "encoder"
        if not all((path / f).exists() for f in FILES):
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(self.cfg["repo"], revision=self.cfg["revision"], allow_patterns=FILES))
        if hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest() != self.cfg["weights_sha256"]:
            raise RuntimeError(f"the encoder weights in {path} are not the pinned ones")
        return path

    def _load(self):
        from transformers import AutoModel, AutoTokenizer
        path = self.folder()
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()

    def encode(self, texts, batch: int = 64) -> np.ndarray:
        """Average the token vectors of each message (the pooling this model was trained with) and scale to length 1."""
        import torch
        if self._model is None:
            self._load()
        texts, by_length = list(texts), np.argsort([len(t) for t in texts])
        out = np.empty((len(texts), self._model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(texts), batch):
                rows = by_length[i:i + batch]
                tokens = self._tokenizer([texts[r] for r in rows], padding=True, truncation=True, max_length=128, return_tensors="pt")
                hidden, mask = self._model(**tokens).last_hidden_state, tokens["attention_mask"][..., None]
                mean = (hidden * mask).sum(1) / mask.sum(1)
                out[rows] = torch.nn.functional.normalize(mean, dim=1).numpy()
        return out

    def encode_cached(self, name: str, texts) -> np.ndarray:
        """encode(), stored on disk. The file name includes a hash of the texts and the model, so a stale file is never read."""
        digest = hashlib.sha256("\n".join([self.cfg["revision"], *texts]).encode()).hexdigest()[:12]
        path = CACHE / f"{name}-{digest}.npy"
        if not path.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(path, self.encode(texts))
        return np.load(path)
