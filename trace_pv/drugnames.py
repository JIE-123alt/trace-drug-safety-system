"""Turn messy reported drug names into one key per active ingredient (set).

AEMS drug names are free text: "LIPITOR 20MG TABS", "atorvastatin calcium",
"ATORVASTATIN.". TRACE prefers the PROD_AI field (active ingredient, filled
by the FDA since 2014Q3) and falls back to DRUGNAME. Both go through the same
cleaning so that they meet the cleaned INN names in the EU label dataset.

What this deliberately does NOT do: guess. A name that cannot be cleaned to a
known ingredient keeps its cleaned text and is reported as unmatched, so the
coverage loss is visible in the dissertation instead of hidden.

An alias file (two columns: alias, ingredient) lets you add brand names and
spelling variants by hand. Keep it small and cite where each row came from.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

# Salt and ester words that do not change the active moiety for our purpose.
SALTS = {
    "HYDROCHLORIDE", "HCL", "HYDROBROMIDE", "SODIUM", "POTASSIUM", "CALCIUM",
    "MAGNESIUM", "SULFATE", "SULPHATE", "MESYLATE", "MESILATE", "MALEATE",
    "FUMARATE", "TARTRATE", "BITARTRATE", "CITRATE", "ACETATE", "SUCCINATE",
    "BESYLATE", "BESILATE", "PHOSPHATE", "DIHYDRATE", "MONOHYDRATE",
    "HEMIHYDRATE", "TRIHYDRATE", "HYDRATE", "ANHYDROUS", "DISODIUM",
    "BROMIDE", "CHLORIDE", "NITRATE", "LACTATE", "TOSYLATE", "DIPROPIONATE",
    "PROPIONATE", "FUROATE", "XINAFOATE", "VALERATE", "MALATE", "OXALATE",
    "MEGLUMINE", "TROMETAMOL", "TROMETHAMINE", "ERBUMINE", "ESTOLATE",
    "MOFETIL", "AXETIL", "MEDOXOMIL", "ETEXILATE", "CILEXETIL", "PIVOXIL", "DIPOTASSIUM",
}
# Dosage form and packaging words that appear in reported names.
FORMS = {
    "TABLET", "TABLETS", "TAB", "TABS", "CAPSULE", "CAPSULES", "CAP", "CAPS",
    "INJECTION", "INJ", "INJECTABLE", "SOLUTION", "SOLN", "SUSPENSION",
    "SYRUP", "CREAM", "OINTMENT", "GEL", "PATCH", "SPRAY", "INHALER",
    "POWDER", "ORAL", "IV", "INTRAVENOUS", "SUBCUTANEOUS", "SC", "PO",
    "EXTENDED", "RELEASE", "ER", "XR", "SR", "CR", "XL", "DR", "ODT",
    "FILM", "COATED", "CHEWABLE", "DROPS", "PEN", "PREFILLED", "SYRINGE",
    "VIAL", "KIT", "FOR", "USE", "UNKNOWN", "GENERIC", "PLAIN",
}
_STRENGTH = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:MG|MCG|UG|µG|G|GM|ML|L|IU|UNITS?|%|MMOL|MEQ)\b(?:\s*/\s*\d*(?:[.,]\d+)?\s*(?:ML|L|G|DOSE|H|HR|HOURS?)\b)?"
)
_RDNA = re.compile(r"\((?:RDNA|RECOMBINANT|GENETICAL\w*)\)|\bRDNA\b")
_COMBO_SPLIT = re.compile(r"\s*(?:/|\\|\+|;|,|\bAND\b|\bWITH\b|&)\s*")
_NON_ALNUM = re.compile(r"[^A-Z0-9 \-]")
_SPACES = re.compile(r"\s+")


def _clean_one(name: str) -> str:
    s = name.upper()
    s = _RDNA.sub(" ", s)
    s = re.sub(r"\([^)]*\)", " ", s)  # drop bracketed notes: "(PFIZER)", "(GENERIC)"
    s = _STRENGTH.sub(" ", s)
    s = _NON_ALNUM.sub(" ", s)
    words = [w for w in _SPACES.split(s) if w and w not in FORMS and not w.isdigit()]
    # Strip salts only when something is left, so "SODIUM CHLORIDE" survives.
    core = [w for w in words if w not in SALTS]
    words = core or words
    return " ".join(words).strip(" -")


@lru_cache(maxsize=500_000)
def clean_name(name: str | None) -> str:
    """Return a canonical key: ingredients cleaned, sorted, joined with ' / '.

    >>> clean_name("Atorvastatin Calcium 20mg tablets")
    'ATORVASTATIN'
    >>> clean_name("aztreonam / avibactam")
    'AVIBACTAM / AZTREONAM'
    """
    if not name or not str(name).strip():
        return ""
    parts = [_clean_one(p) for p in _COMBO_SPLIT.split(str(name).upper())]
    parts = sorted({p for p in parts if p})
    return " / ".join(parts)


def load_aliases(path: Path | None) -> dict[str, str]:
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path, dtype=str, comment="#").dropna()
    return {clean_name(a): clean_name(i) for a, i in zip(df["alias"], df["ingredient"])}


def normalise_drugs(drug: pd.DataFrame, vocabulary: set[str] | None = None,
                    aliases: dict[str, str] | None = None) -> pd.DataFrame:
    """Add drug_key and key_source columns to a DRUG table.

    key_source records how the key was found, so coverage can be audited:
    'prod_ai', 'drugname', 'alias', or 'unmatched' (cleaned text not in the
    vocabulary). With no vocabulary, everything cleaned counts as matched.
    """
    aliases = aliases or {}
    out = drug.copy()
    ai = out["prod_ai"].fillna("").map(clean_name)
    dn = out["drugname"].fillna("").map(clean_name)

    def resolve(k: str) -> str:
        return aliases.get(k, k)

    ai_r, dn_r = ai.map(resolve), dn.map(resolve)
    if vocabulary is None:
        use_ai = ai_r != ""
        out["drug_key"] = ai_r.where(use_ai, dn_r)
        out["key_source"] = pd.Series("drugname", index=out.index).where(~use_ai, "prod_ai")
    else:
        in_ai, in_dn = ai_r.isin(vocabulary), dn_r.isin(vocabulary)
        out["drug_key"] = ai_r.where(in_ai, dn_r.where(in_dn, ai_r.where(ai_r != "", dn_r)))
        src = pd.Series("unmatched", index=out.index)
        src[in_dn] = "drugname"
        src[in_ai] = "prod_ai"
        was_alias = (ai != ai_r) & in_ai | (dn != dn_r) & in_dn & ~in_ai
        src[was_alias] = "alias"
        out["key_source"] = src
    return out
