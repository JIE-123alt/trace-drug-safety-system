import pandas as pd

from trace_pv.drugnames import clean_name, normalise_drugs


def test_clean_name_strips_strength_form_and_salt():
    assert clean_name("Atorvastatin Calcium 20mg tablets") == "ATORVASTATIN"
    assert clean_name("SPIRONOLACTONE 25 MG") == "SPIRONOLACTONE"
    assert clean_name("Insulin human (rDNA)") == "INSULIN HUMAN"
    assert clean_name("metformin hydrochloride 500 mg/5 ml oral solution") == "METFORMIN"


def test_salt_only_names_survive():
    assert clean_name("Sodium chloride") == "SODIUM CHLORIDE"


def test_combinations_are_order_independent():
    assert clean_name("aztreonam / avibactam") == clean_name("AVIBACTAM\\AZTREONAM") == "AVIBACTAM / AZTREONAM"


def test_normalise_prefers_prod_ai_and_marks_unmatched():
    df = pd.DataFrame({"drugname": ["LIPITOR", "Atorvastatin", "MYSTERY PILL"],
                       "prod_ai": ["ATORVASTATIN CALCIUM", "", ""]})
    out = normalise_drugs(df, vocabulary={"ATORVASTATIN"})
    assert out["drug_key"].tolist()[:2] == ["ATORVASTATIN", "ATORVASTATIN"]
    assert out["key_source"].tolist() == ["prod_ai", "drugname", "unmatched"]


def test_aliases_resolve_brand_names():
    df = pd.DataFrame({"drugname": ["LIPITOR"], "prod_ai": [""]})
    out = normalise_drugs(df, vocabulary={"ATORVASTATIN"}, aliases={"LIPITOR": "ATORVASTATIN"})
    assert out.loc[0, "drug_key"] == "ATORVASTATIN" and out.loc[0, "key_source"] == "alias"
