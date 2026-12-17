"""Synthetic AEMS quarters for tests. No real data is needed to run the suite."""
import zipfile
from pathlib import Path

import pytest

DEMO_H = "primaryid$caseid$caseversion$i_f_code$event_dt$mfr_dt$init_fda_dt$fda_dt$rept_cod$auth_num$mfr_num$mfr_sndr$lit_ref$age$age_cod$age_grp$sex$e_sub$wt$wt_cod$rept_dt$to_mfr$occp_cod$reporter_country$occr_country"
DRUG_H = "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$val_vbm$route$dose_vbm$cum_dose_chr$cum_dose_unit$dechal$rechal$lot_num$exp_dt$nda_num$dose_amt$dose_unit$dose_form$dose_freq"
REAC_H = "primaryid$caseid$pt$drug_rec_act"
INDI_H = "primaryid$caseid$indi_drug_seq$indi_pt"


def demo(pid, cid, ver, fda_dt, init=None):
    return f"{pid}${cid}${ver}$I$$${init or fda_dt}${fda_dt}$EXP$$$$$50$YR$$F$Y$$$$$MD$US$US"


def drug(pid, cid, seq, role, name, ai):
    return f"{pid}${cid}${seq}${role}${name}${ai}$1$ORAL$$$$$$$$$$$$"


def reac(pid, cid, pt):
    return f"{pid}${cid}${pt}$"


def indi(pid, cid, seq, pt):
    return f"{pid}${cid}${seq}${pt}"


def write_quarter(path: Path, yy: str, q: int, demo_rows, drug_rows, reac_rows, deleted=None, indi_rows=None):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"ASCII/DEMO{yy}Q{q}.txt", "\n".join([DEMO_H, *demo_rows]) + "\n")
        zf.writestr(f"ASCII/DRUG{yy}Q{q}.txt", "\n".join([DRUG_H, *drug_rows]) + "\n")
        zf.writestr(f"ASCII/REAC{yy}Q{q}.txt", "\n".join([REAC_H, *reac_rows]) + "\n")
        if deleted:
            zf.writestr(f"Deleted/DELE{yy}Q{q}.txt", "\n".join(deleted) + "\n")
        if indi_rows:
            zf.writestr(f"ASCII/INDI{yy}Q{q}.txt", "\n".join([INDI_H, *indi_rows]) + "\n")


@pytest.fixture
def tiny_aems(tmp_path):
    """Two quarters. Case 100 has a follow-up in Q2 that adds a reaction; case
    300 is deleted by the FDA; case 400 is a malformed line."""
    raw = tmp_path / "raw"
    raw.mkdir()
    write_quarter(
        raw / "faers_ascii_2020q1.zip", "20", 1,
        [demo(1001, 100, 1, "20200115"), demo(2001, 200, 1, "20200210"), demo(3001, 300, 1, "20200301")],
        [drug(1001, 100, 1, "PS", "LIPITOR 20MG TABLETS", "ATORVASTATIN CALCIUM"),
         drug(2001, 200, 1, "PS", "Atorvastatin", ""),
         drug(2001, 200, 2, "C", "ASPIRIN", "ASPIRIN"),
         drug(3001, 300, 1, "PS", "ASPIRIN", "ASPIRIN")],
        [reac(1001, 100, "Myalgia"), reac(2001, 200, "Myalgia"), reac(2001, 200, "Nausea"),
         reac(3001, 300, "Nausea")],
    )
    write_quarter(
        raw / "faers_ascii_2020q2.zip", "20", 2,
        [demo(1002, 100, 2, "20200505", init="20200115"), demo(5001, 500, 1, "20200601"),
         "4001$400$broken"],
        [drug(1002, 100, 1, "PS", "LIPITOR", "ATORVASTATIN CALCIUM"),
         drug(5001, 500, 1, "PS", "SPIRONOLACTONE 25 MG", "SPIRONOLACTONE")],
        [reac(1002, 100, "Myalgia"), reac(1002, 100, "Erectile dysfunction"),
         reac(5001, 500, "Acute kidney injury")],
        deleted=["300"],
    )
    return tmp_path
