"""Download, check and clean the messages, and attach team labels."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, load_config

RAW = ROOT / "data" / "raw"


class DataError(ValueError):
    """The data is not what the experiment expects."""


def fetch(source: str) -> Path:
    """Download one source at its pinned commit. Every file must match its recorded SHA-256."""
    cfg, folder = load_config("experiment")["data"][source], RAW / source
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in cfg["files"].items():
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(f"{cfg['base']}/{name}", timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise DataError(f"{path} does not match its recorded hash; delete it and run again")
    return folder


def clean(text: str) -> str:
    """Repair the encoding and whitespace only. Case, punctuation and typos stay, because a live ticket has them too."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def comparable(text: str) -> str:
    """Letters and digits only, lower case. Used to spot repeated messages, never as model input."""
    return re.sub(r"[^a-z0-9]+", " ", clean(text).lower().replace("'", "").replace("’", "")).strip()


def team_table(swap_borderline: bool = False) -> pd.DataFrame:
    """One row per intent: its team. swap_borderline sends every borderline intent to its runner-up team."""
    cfg = load_config("teams")
    rows = [(intent, team) for team, spec in cfg["teams"].items() for intent in spec["intents"]]
    table = pd.DataFrame(rows, columns=["intent", "team"])
    if table.intent.duplicated().any():
        raise DataError(f"intents with two teams: {table.intent[table.intent.duplicated()].tolist()}")
    if swap_borderline:
        table["team"] = [cfg["borderline"].get(i, t) for i, t in zip(table.intent, table.team)]
    return table


def team_names() -> list[str]:
    return list(load_config("teams")["teams"])


def load_tickets() -> tuple[pd.DataFrame, dict]:
    """All BANKING77 messages with exact repeats removed. Returns (tickets, audit of what was removed).

    The published train and test files are pooled: many published test messages nearly repeat a training message,
    so this project makes its own split (partition.py).
    """
    folder = fetch("banking77")
    raw = pd.concat([pd.read_csv(folder / f).assign(source=f[:-4]) for f in ("train.csv", "test.csv")], ignore_index=True)
    raw = raw.rename(columns={"category": "intent"})
    teams = team_table().set_index("intent").team
    if raw.isna().any().any() or set(raw.intent) != set(teams.index):
        raise DataError("missing values, or the intents in the data and in teams.yaml differ")
    raw["text"], raw["key"] = raw.text.map(clean), raw.text.map(comparable)
    clash = raw.groupby("key").intent.transform("nunique") > 1
    empty = raw.key == ""
    kept = raw[~clash & ~empty].drop_duplicates("key").reset_index(drop=True)
    names = team_names()
    kept["team"] = kept.intent.map(teams).map(names.index)
    audit = {"raw_messages": len(raw), "same_text_different_intent": int(clash.sum()), "empty": int(empty.sum()),
             "exact_repeats": int((~clash & ~empty).sum() - len(kept)), "kept": len(kept)}
    return kept.drop(columns="key"), audit


def load_off_topic() -> pd.DataFrame:
    """Messages that no bank team should receive, sampled from the non-financial part of CLINC150."""
    cfg, folder = load_config("experiment")["data"]["clinc150"], fetch("clinc150")
    domains = json.loads((folder / "domains.json").read_text())
    allowed = {i for d, intents in domains.items() if d not in cfg["exclude_domains"] for i in intents} - set(cfg["exclude_intents"])
    rows = [(clean(t), i) for t, i in json.loads((folder / "data_full.json").read_text())["test"] if i in allowed]
    pool = pd.DataFrame(rows, columns=["text", "intent"]).drop_duplicates("text")
    return pool.sample(cfg["sample"], random_state=0).sort_index().reset_index(drop=True)


def describe(tickets: pd.DataFrame) -> dict:
    """The numbers behind the data section of the report."""
    words = tickets.text.str.split().str.len()
    names = np.array(team_names())
    return {"messages": len(tickets), "intents": int(tickets.intent.nunique()), "words_median": float(words.median()), "words_p95": float(words.quantile(.95)),
            "words_max": int(words.max()), "smallest_intent": int(tickets.intent.value_counts().min()), "largest_intent": int(tickets.intent.value_counts().max()),
            "per_team": {names[t]: int(n) for t, n in tickets.team.value_counts().sort_index().items()}}
