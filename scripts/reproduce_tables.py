#!/usr/bin/env python3
"""
Standalone reproduction script for:
"Judicial Deference in Socio-Economic Rights in India and South Africa"

Uses two-sided Fisher's Exact Tests, normalized Shannon entropy (H / log2 K),
and includes both All-India SER and Apex-to-Apex (SC of India vs SA CC) checks.
Zero external dependencies (Python 3.9+ standard library only).
"""
import json
import math
from collections import Counter
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cases_consensus_229.jsonl"
SER_CATS = {"SER_health_food", "SER_housing_eviction", "SER_education_disability", "funding_FCRA_welfare"}


def cohens_kappa(y1, y2):
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in set(c1) | set(c2))
    return po, (1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe))


def fleiss_kappa(rows):
    N, k = len(rows), len(rows[0])
    cats = sorted({x for r in rows for x in r}, key=str)
    ci = {c: i for i, c in enumerate(cats)}
    cnt = [[0] * len(cats) for _ in range(N)]
    for i, r in enumerate(rows):
        for x in r:
            cnt[i][ci[x]] += 1
    pj = [sum(cnt[i][j] for i in range(N)) / (N * k) for j in range(len(cats))]
    Pi = [(sum(c * c for c in cnt[i]) - k) / (k * (k - 1)) for i in range(N)]
    Pbar = sum(Pi) / N
    Pe = sum(p * p for p in pj)
    return 1.0 if Pe >= 1.0 else (Pbar - Pe) / (1.0 - Pe)


def entropy(vals):
    c = Counter(vals)
    n = len(vals)
    return -sum((v / n) * math.log2(v / n) for v in c.values()) if n else 0.0


def fisher_exact_2x2(a, b, c, d):
    r1, r2 = a + b, c + d
    c1, c2 = a + c, b + d
    n = r1 + r2
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c2 == 0:
        return 1.0, 0.0
    def hypergeom(x):
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)
    p_obs = hypergeom(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_two = min(1.0, sum(hypergeom(x) for x in range(lo, hi + 1) if hypergeom(x) <= p_obs + 1e-12))
    or_v = (a * d) / (b * c) if (b * c) else float("inf")
    return p_two, or_v


def main():
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} judgments from {DATA_PATH.name}\n")

    print("=== TABLE 1: Full-Corpus 3-Model Inter-Coder Reliability (N=229) ===")
    for fld in ("disposition", "right_framing", "review_standard", "evidentiary_demand", "budgetary_policy_deference"):
        y_ds = [r[f"ds_{fld}"] for r in rows]
        y_mm = [r[f"mm_{fld}"] for r in rows]
        y_qw = [r[f"qw_{fld}"] for r in rows]
        p_dm, k_dm = cohens_kappa(y_ds, y_mm)
        p_mq, k_mq = cohens_kappa(y_mm, y_qw)
        p_dq, k_dq = cohens_kappa(y_ds, y_qw)
        fk = fleiss_kappa([[y_ds[i], y_mm[i], y_qw[i]] for i in range(len(rows))])
        print(f"  {fld:27s} | DS-MM {p_dm*100:5.1f}% (k={k_dm:.3f}) | MM-QW {p_mq*100:5.1f}% (k={k_mq:.3f}) | DS-QW {p_dq*100:5.1f}% (k={k_dq:.3f}) | Fleiss={fk:.3f}")

    e_ds = [r["ds_evidentiary_demand"] == 0 for r in rows]
    e_mm = [r["mm_evidentiary_demand"] == 0 for r in rows]
    e_qw = [r["qw_evidentiary_demand"] == 0 for r in rows]
    p_dm, k_dm = cohens_kappa(e_ds, e_mm)
    p_mq, k_mq = cohens_kappa(e_mm, e_qw)
    p_dq, k_dq = cohens_kappa(e_ds, e_qw)
    fk = fleiss_kappa([[e_ds[i], e_mm[i], e_qw[i]] for i in range(len(rows))])
    print(f"  {'evidentiary_demand_zero':27s} | DS-MM {p_dm*100:5.1f}% (k={k_dm:.3f}) | MM-QW {p_mq*100:5.1f}% (k={k_mq:.3f}) | DS-QW {p_dq*100:5.1f}% (k={k_dq:.3f}) | Fleiss={fk:.3f}")

    ser = [r for r in rows if r["true_category"] in SER_CATS]
    sc_ser = [r for r in ser if r["court_level"] == "SC"]
    ctrl = [r for r in rows if r["true_category"] == "control_speech_privacy"]
    sa = [r for r in rows if r["true_category"] == "SA_SER"]
    in_rel = ser + ctrl

    print("\n=== TABLE 2: Consensus Review-Standard Dispersion (Raw & Normalized Entropy) ===")
    for name, grp, k_max in [("India SER", ser, 6), ("South Africa CC", sa, 5), ("India Speech/Privacy", ctrl, 6)]:
        h = entropy([r["cons_review_standard"] for r in grp])
        h_norm = h / math.log2(k_max)
        print(f"  {name:22s} (n={len(grp):3d}, K={k_max}): H={h:.3f} bits | H_norm={h_norm:.3f} | {dict(Counter(r['cons_review_standard'] for r in grp))}")

    print("\n=== TABLE 3: Cross-Model Robustness Check (Two-Sided Fisher's Exact Tests) ===")
    for label, pfx in [("DeepSeek", "ds"), ("MiniMax M4", "mm"), ("Qwen4-35B", "qw"), ("3-Model Consensus", "cons")]:
        h_s = entropy([r[f"{pfx}_review_standard"] for r in ser]) / math.log2(6)
        h_a = entropy([r[f"{pfx}_review_standard"] for r in sa]) / math.log2(5)
        h_c = entropy([r[f"{pfx}_review_standard"] for r in ctrl]) / math.log2(6)

        in_e0 = sum(r[f"{pfx}_evidentiary_demand"] == 0 for r in ser)
        sa_e0 = sum(r[f"{pfx}_evidentiary_demand"] == 0 for r in sa)
        p1, _ = fisher_exact_2x2(in_e0, len(ser) - in_e0, sa_e0, len(sa) - sa_e0)

        sc_e0 = sum(r[f"{pfx}_evidentiary_demand"] == 0 for r in sc_ser)
        p1_apex, _ = fisher_exact_2x2(sc_e0, len(sc_ser) - sc_e0, sa_e0, len(sa) - sa_e0)

        in_put = [r for r in ser if r["cites_puttaswamy_or_modern_dental"]]
        sa_gro = [r for r in sa if r["cites_grootboom_or_tac"]]
        p_e2 = sum(r[f"{pfx}_evidentiary_demand"] == 2 for r in in_put)
        g_e2 = sum(r[f"{pfx}_evidentiary_demand"] == 2 for r in sa_gro)
        p2, _ = fisher_exact_2x2(p_e2, len(in_put) - p_e2, g_e2, len(sa_gro) - g_e2)

        rf_no = [r for r in in_rel if r[f"{pfx}_right_framing"] == "reframed_as_no_right"]
        rf_co = [r for r in in_rel if r[f"{pfx}_right_framing"] == "core_right_recognized"]
        rf_no_sw = sum(r[f"{pfx}_disposition"] == "state_win" for r in rf_no)
        rf_co_sw = sum(r[f"{pfx}_disposition"] == "state_win" for r in rf_co)
        p3, or3 = fisher_exact_2x2(rf_no_sw, len(rf_no) - rf_no_sw, rf_co_sw, len(rf_co) - rf_co_sw)

        in_bt = [r for r in ser if r[f"{pfx}_budgetary_policy_deference"]]
        sa_bt = [r for r in sa if r[f"{pfx}_budgetary_policy_deference"]]
        in_bsw = sum(r[f"{pfx}_disposition"] == "state_win" for r in in_bt)
        sa_bsw = sum(r[f"{pfx}_disposition"] == "state_win" for r in sa_bt)
        p4, _ = fisher_exact_2x2(in_bsw, len(in_bt) - in_bsw, sa_bsw, len(sa_bt) - sa_bsw)

        print(f"  [{label}]")
        print(f"    Norm Entropy (IN SER / SA / IN Ctrl): {h_s:.3f} / {h_a:.3f} / {h_c:.3f}")
        print(f"    evid=0 (All IN SER vs SA): {in_e0}/{len(ser)} ({100*in_e0/len(ser):.1f}%) vs {sa_e0}/{len(sa)} ({100*sa_e0/len(sa):.1f}%) | Fisher p={p1:.4f}")
        print(f"    evid=0 (Apex SC IN vs SA): {sc_e0}/{len(sc_ser)} ({100*sc_e0/len(sc_ser):.1f}%) vs {sa_e0}/{len(sa)} ({100*sa_e0/len(sa):.1f}%) | Fisher p={p1_apex:.4f}")
        print(f"    Citation evid=2 (Puttaswamy vs Grootboom): {p_e2}/{len(in_put)} ({100*p_e2/len(in_put):.1f}%) vs {g_e2}/{len(sa_gro)} ({100*g_e2/len(sa_gro):.1f}%) | Fisher p={p2:.4f}")
        print(f"    Right Reframing state_win: {rf_no_sw}/{len(rf_no)} ({100*rf_no_sw/len(rf_no):.1f}%) vs {rf_co_sw}/{len(rf_co)} ({100*rf_co_sw/len(rf_co):.1f}%) | Fisher p={p3:.2e} OR={or3:.1f}")
        print(f"    bud=True state_win (IN vs SA): {in_bsw}/{len(in_bt)} ({100*in_bsw/len(in_bt):.1f}%) vs {sa_bsw}/{len(sa_bt)} ({100*sa_bsw/len(sa_bt):.1f}%) | Fisher p={p4:.4f}")

    print("\n=== TABLE 4: Consensus Pre/Post Puttaswamy & SC vs HC (India SER, n=140) ===")
    for name, sub in [
        ("Pre-Puttaswamy (<2017-08)", [r for r in ser if r["date"] < "2017-08-24"]),
        ("Post-Puttaswamy (>=2017-08)", [r for r in ser if r["date"] >= "2017-08-24"]),
        ("Supreme Court of India", [r for r in ser if r["court_level"] == "SC"]),
        ("High Courts", [r for r in ser if r["court_level"] == "HC"]),
    ]:
        n = len(sub)
        e0 = sum(r["cons_evidentiary_demand"] == 0 for r in sub)
        e2 = sum(r["cons_evidentiary_demand"] == 2 for r in sub)
        sw = sum(r["cons_disposition"] == "state_win" for r in sub)
        print(f"  {name:28s} (n={n:3d}): evid=0 {100*e0/n:4.1f}% | evid=2 {100*e2/n:4.1f}% | state_win {100*sw/n:4.1f}%")


if __name__ == "__main__":
    main()
