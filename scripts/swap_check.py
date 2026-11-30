"""Swap-in during the accepted measurements that were logged with vmstat (sessions 3 and 4).

For each one-thread option-scoring run logged with vmstat, every question is placed in time
(its end = run end minus the durations of the questions after it) and flagged if it overlaps
a vmstat minute with swap-in. The energy of each question is compared, paired by question,
with the same question in a reference run of the same format that had no vmstat log, and the
setting mean is recomputed with the flagged questions set to the unflagged ratio.

Usage: python scripts/swap_check.py results/raw > results/analysis/swap_check.txt
"""
import sys, os
import numpy as np
import pandas as pd

raw = sys.argv[1] if len(sys.argv) > 1 else "results/raw"


def vmstat(path):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 19 and p[0].isdigit():
            rows.append(dict(si=int(p[6]), so=int(p[7]), t=pd.Timestamp(p[17] + " " + p[18])))
    return pd.DataFrame(rows)


d = pd.read_csv(os.path.join(raw, "sweep_items.csv"))
d["rep"] = d.rep.astype(str)
key = ["task", "doc_id"]
rng = np.random.default_rng(0)

runs = [
    # label, rep, vmstat log, run end (from sweep_items_runs.jsonl), reference run
    ("medilite_Q4_K_M_t1", "2", "logs/vmstat_night.txt", "2026-11-18T12:19:31", ("medilite_Q4_K_M_t1", "1")),
    ("medilite_Q8_0_t1", "1", "logs/vmstat_night2.txt", "2026-11-18T22:46:58", ("medilite_Q8_0_t2", "1")),
]

print("== Swap-in during accepted option-scoring runs logged with vmstat (si in KiB/s per minute)")
for lab, rep, vf, fin, ref in runs:
    v = vmstat(os.path.join(raw, vf))
    g = d[(d.model == lab) & (d.rep == rep)].reset_index(drop=True)
    fin = pd.Timestamp(fin)
    sec = g.seconds.values
    end = fin - pd.to_timedelta(np.cumsum(sec[::-1])[::-1] - sec, unit="s")
    start = end - pd.to_timedelta(sec, unit="s")
    w = v[(v.t > start.min()) & (v.t <= fin)]
    g["flag"] = [((v.si > 0) & (v.t > s) & (v.t - pd.Timedelta(seconds=60) < e)).any()
                 for s, e in zip(start, end)]
    r = d[(d.model == ref[0]) & (d.rep == ref[1])]
    m = g.merge(r[key + ["joules"]], on=key, suffixes=("", "_ref"))
    m["ratio"] = m.joules / m.joules_ref
    f, o = m[m.flag].ratio.values, m[~m.flag].ratio.values
    diff = f.mean() / o.mean() - 1
    boots = [rng.choice(f, len(f)).mean() / rng.choice(o, len(o)).mean() - 1 for _ in range(5000)]
    lo, hi = np.percentile(np.array(boots) * 100, [2.5, 97.5])
    adj = (m.joules_ref * np.where(m.flag, o.mean(), m.ratio)).mean()
    print(f"{lab} rep {rep}: swap-in in {(w.si > 0).sum()}/{len(w)} minutes, "
          f"about {w.si.sum() * 60 / 1024:.1f} MiB in total")
    print(f"  questions overlapping swap-in minutes: {len(f)}/{len(m)}; energy relative to {ref[0]} rep {ref[1]}: "
          f"{100 * diff:+.2f}% [{lo:+.2f}, {hi:+.2f}] versus the other questions")
    print(f"  setting mean {m.joules.mean():.1f} J/q; with those questions at the others' ratio "
          f"{adj:.1f} J/q ({100 * (adj / m.joules.mean() - 1):+.2f}%)")

v = vmstat(os.path.join(raw, "logs/vmstat_night2.txt"))
w = v[v.t > pd.Timestamp("2026-11-18 22:47:00")]
print(f"generation session (session 4, includes model loads): swap-in in {(w.si > 0).sum()}/{len(w)} minutes, "
      f"about {w.si.sum() * 60 / 1024:.1f} MiB in total")

inv = pd.read_csv(os.path.join(raw, "invalid_Q8_0_t1_night1.csv"))
acc = d[(d.model == "medilite_Q8_0_t1") & (d.rep == "1")]
print(f"\n== Discarded run (Q8_0, 1 thread, session 3), excluded because its scores did not match: "
      f"{inv.joules.mean():.1f} J/q, {inv.seconds.mean():.1f} s/q; accepted remeasurement "
      f"{acc.joules.mean():.1f} J/q, {acc.seconds.mean():.1f} s/q")
