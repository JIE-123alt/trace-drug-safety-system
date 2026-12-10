"""Where TRACE keeps its files.

Everything lives under one data folder so the whole pipeline can be moved or
deleted in one go. Override the location with the TRACE_DATA environment
variable, for example on a lab machine with a bigger disk.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:  # downloaded AEMS zip files, untouched
        return self.root / "raw"

    @property
    def interim(self) -> Path:  # one parquet file per quarter and table
        return self.root / "interim"

    @property
    def processed(self) -> Path:  # counts, scores and evaluation outputs
        return self.root / "processed"

    @property
    def reference(self) -> Path:  # answer keys (EU label dataset, MADRAC list)
        return self.root / "reference"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.interim, self.processed, self.reference):
            p.mkdir(parents=True, exist_ok=True)
        return self


def default_paths() -> Paths:
    root = Path(os.environ.get("TRACE_DATA", Path(__file__).resolve().parent.parent / "data"))
    return Paths(root)
