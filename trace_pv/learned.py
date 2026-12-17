"""A learned shortlist ranker, trained on an earlier cutoff.

The classical scores rank a drug's events by how disproportionate they are,
which puts use errors ("off label use") and the treated disease ("disease
progression") at the top. A regulator's label history says which kinds of
term tend to become label changes. This model combines the two: logistic
regression on disproportionality features plus label-history features.

No leakage, by construction:
* features at cutoff T use only reports up to T and labels dated up to T;
* the model is trained at an earlier cutoff T0 with outcomes in (T0, T0+h],
  and h must end by T, so every training label was public at T;
* pairs labelled after T0+h stay in training as negatives, because at T
  nobody knew they would be labelled.

It is also the stronger baseline TRACE has to beat: published ML on FAERS
(Sadeqi et al., arXiv 2612.11576, preprint) beats PRR/BCPNN/EBGM by a wide
margin, so beating EBGM alone would not be enough.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, special

FEATURES = (
    # disproportionality (reports up to the cutoff)
    "log_a", "log_eb05", "ic025", "log_ror_lower", "log_n_event", "log_n_drug",
    # the term's label history across all EU drugs (labels dated up to the cutoff)
    "term_ever_labelled", "log_term_labels", "log_term_recent_additions",
    # this drug's own label at the cutoff (missing for drugs outside the EU dataset)
    "hlt_on_drug_label", "log_soc_on_drug_label", "log_drug_label_size", "log_drug_years",
)
DRUG_LEVEL = ("hlt_on_drug_label", "log_soc_on_drug_label", "log_drug_label_size", "log_drug_years")
REPORT_FEATURES = FEATURES[:6]
HISTORY_FEATURES = FEATURES[6:]
# Ablations: which kind of information carries the ranking? "history_only"
# never sees a report count, so it plays the same role as the agent's
# no-data arm: what you get from knowing which terms tend to be labelled.
VARIANTS = {"learned": FEATURES, "learned_reports_only": REPORT_FEATURES,
            "learned_history_only": HISTORY_FEATURES}
# Drug-class information (classes.class_features): is the event a signal for
# this drug's ATC siblings, and is it already on a sibling's label? Built
# after the test splits were scored, so it is judged on validation and on
# PRAC meetings published later, never on the spent test splits.
CLASS_FEATURES = ("log_class_signal_drugs", "class_signal_share", "log_class_labelled_drugs")
CLASS_VARIANTS = {"learned_class": FEATURES + CLASS_FEATURES}


def _on_label_date(ref: pd.DataFrame) -> pd.Series:
    d = ref["date_added"].where(ref["status"] != "baseline", ref["drug_first_label"])
    return d.fillna(ref["drug_first_label"])


def features(cand: pd.DataFrame, reference: pd.DataFrame, cutoff: pd.Timestamp,
             recent_years: float = 5.0) -> pd.DataFrame:
    """One row of FEATURES per candidate (same index). Drug-level features
    are NaN for drugs the EU dataset does not cover; the model fills them
    with the training mean."""
    cutoff = pd.Timestamp(cutoff)
    ref = reference.rename(columns={"pt": "event"}) if "event" not in reference else reference
    known = ref[_on_label_date(ref) <= cutoff]
    since = cutoff - pd.DateOffset(days=int(round(365.25 * recent_years)))
    recent = ref[(ref["status"] == "post_approval") & (ref["date_added"] > since) & (ref["date_added"] <= cutoff)]

    term_labels = known.groupby("event")["drug_key"].nunique()
    term_recent = recent.groupby("event").size()
    # MedDRA grouping only from terms already on some label by the cutoff:
    # a term's presence in the full dataset would reveal that it gets labelled.
    hlt_of = known.dropna(subset=["hlt"]).drop_duplicates("event").set_index("event")["hlt"] \
        if "hlt" in known else pd.Series(dtype=object)
    soc_of = known.dropna(subset=["soc"]).drop_duplicates("event").set_index("event")["soc"] \
        if "soc" in known else pd.Series(dtype=object)
    kd = known[["drug_key", "event"]].assign(hlt=known["event"].map(hlt_of), soc=known["event"].map(soc_of))
    drug_hlt = kd.dropna(subset=["hlt"])[["drug_key", "hlt"]].drop_duplicates().assign(_hlt=1.0)
    drug_soc = kd.dropna(subset=["soc"]).groupby(["drug_key", "soc"]).size().rename("_soc").reset_index()
    label_size = known.groupby("drug_key")["event"].nunique()
    first = ref.groupby("drug_key")["drug_first_label"].min()
    years = ((cutoff - first).dt.days / 365.25).where(first <= cutoff)

    c = cand
    out = pd.DataFrame(index=c.index)
    out["log_a"] = np.log(c["a"].astype(float))
    out["log_eb05"] = np.log(c["eb05"].astype(float).clip(lower=1e-6))
    out["ic025"] = c["ic025"].astype(float)
    out["log_ror_lower"] = np.log(c["ror_lower"].astype(float).fillna(0).clip(lower=1e-3))
    out["log_n_event"] = np.log(c["n_event"].astype(float))
    out["log_n_drug"] = np.log(c["n_drug"].astype(float))
    out["term_ever_labelled"] = c["event"].isin(term_labels.index).astype(float)
    out["log_term_labels"] = np.log1p(c["event"].map(term_labels).fillna(0))
    out["log_term_recent_additions"] = np.log1p(c["event"].map(term_recent).fillna(0))
    on_eu = c["drug_key"].isin(set(ref["drug_key"]))
    keyed = pd.DataFrame({"drug_key": c["drug_key"].to_numpy(), "hlt": c["event"].map(hlt_of).to_numpy(),
                          "soc": c["event"].map(soc_of).to_numpy()})
    keyed = (keyed.merge(drug_hlt, on=["drug_key", "hlt"], how="left")
             .merge(drug_soc, on=["drug_key", "soc"], how="left"))
    out["hlt_on_drug_label"] = keyed["_hlt"].fillna(0).to_numpy()
    out["log_soc_on_drug_label"] = np.log1p(keyed["_soc"].fillna(0).to_numpy())
    out["log_drug_label_size"] = np.log1p(c["drug_key"].map(label_size).fillna(0))
    out["log_drug_years"] = np.log1p(c["drug_key"].map(years).clip(lower=0))
    out.loc[~on_eu, list(DRUG_LEVEL)] = np.nan
    cols = list(FEATURES)
    if "class_signal_drugs" in c:  # NaN for drugs with no ATC class: filled with the training mean
        out["log_class_signal_drugs"] = np.log1p(c["class_signal_drugs"].astype(float))
        out["class_signal_share"] = c["class_signal_drugs"].astype(float) / c["class_drugs"].astype(float).where(
            c["class_drugs"].astype(float) > 0)
        out["log_class_labelled_drugs"] = np.log1p(c["class_labelled_drugs"].astype(float))
        cols += list(CLASS_FEATURES)
    return out[cols]


@dataclass
class LogisticRanker:
    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    info: dict = field(default_factory=dict)

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        x = X[list(self.features)].to_numpy(float)
        x = np.where(np.isnan(x), self.mean, x)  # missing = training mean
        return (x - self.mean) / self.scale

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Probability that the pair reaches a label within the horizon."""
        return special.expit(self._z(X) @ self.coef + self.intercept)

    def as_dict(self) -> dict:
        return {"intercept": self.intercept,
                "coef_per_sd": dict(zip(self.features, map(float, self.coef))),
                "feature_mean": dict(zip(self.features, map(float, self.mean))),
                "feature_sd": dict(zip(self.features, map(float, self.scale))), **self.info}


def fit(X: pd.DataFrame, y: np.ndarray, l2: float = 1.0) -> LogisticRanker:
    """L2-penalised logistic regression on standardised features (penalty
    on the slopes only). Plain maximum likelihood otherwise, so the output is
    a probability, which TRACE needs for calibration."""
    cols = tuple(X.columns)
    x = X.to_numpy(float)
    seen = (~np.isnan(x)).sum(axis=0)
    mean = np.where(seen > 0, np.nansum(x, axis=0) / np.maximum(seen, 1), 0.0)  # all-missing column -> 0
    x = np.where(np.isnan(x), mean, x)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x - mean) / scale
    y = np.asarray(y, float)

    def loss(w):
        eta = z @ w[1:] + w[0]
        p = special.expit(eta)
        ll = np.sum(np.logaddexp(0, eta) - y * eta)
        g = np.r_[np.sum(p - y), z.T @ (p - y)]
        return ll + 0.5 * l2 * w[1:] @ w[1:], g + np.r_[0.0, l2 * w[1:]]

    base = np.clip(y.mean(), 1e-9, 1 - 1e-9)
    w0 = np.r_[special.logit(base), np.zeros(z.shape[1])]
    r = optimize.minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return LogisticRanker(cols, mean, scale, r.x[1:], float(r.x[0]),
                          {"converged": bool(r.success), "train_rows": int(len(y)),
                           "train_positives": int(y.sum()), "neg_log_lik": float(r.fun)})


def train_frame(scored: pd.DataFrame, reference: pd.DataFrame, train_cutoff: pd.Timestamp,
                horizon_years: float, use_by: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Training rows at train_cutoff: outcome = label added in
    (train_cutoff, train_cutoff + horizon]. Refuses a window that ends after
    use_by, the cutoff the model will be applied at, so every training label
    was public by then. Pairs labelled later stay in as negatives."""
    from .evaluate import build_eval_frame
    train_cutoff, use_by = pd.Timestamp(train_cutoff), pd.Timestamp(use_by)
    end = train_cutoff + pd.DateOffset(days=int(round(365.25 * horizon_years)))
    if end > use_by:
        raise ValueError(f"Training outcomes run to {end.date()}, after the cutoff {use_by.date()} the model "
                         f"is used at; pick an earlier training cutoff or a shorter horizon")
    frame = build_eval_frame(scored, reference, train_cutoff, horizon_years, include_late_positives=True)
    return frame.candidates, dict(frame.audit, train_cutoff=str(train_cutoff.date()), outcomes_until=str(end.date()))


def train_and_score(train: pd.DataFrame, train_cutoff, frame: pd.DataFrame, cutoff,
                    reference: pd.DataFrame, l2: float = 1.0,
                    variants: dict[str, tuple[str, ...]] | None = None
                    ) -> tuple[dict[str, np.ndarray], dict[str, LogisticRanker]]:
    """Fit each variant (name -> feature subset) on the training rows, then
    score `frame` (candidates at `cutoff`). Features are built once."""
    variants = variants or {"learned": FEATURES}
    x_train = features(train, reference, train_cutoff)
    x_frame = features(frame, reference, cutoff)
    y = train["label"].to_numpy()
    scores, models = {}, {}
    for name, cols in variants.items():
        models[name] = fit(x_train[list(cols)], y, l2)
        scores[name] = models[name].predict(x_frame)
    return scores, models
