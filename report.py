#!/usr/bin/env python3
"""Summarise results/*.json for speed, memory, power, and pairwise MMLU-Pro quality."""
import json, math, statistics
from bench import CFG, ROOT

data = {s["name"]: json.loads(p.read_text()) for s in CFG["setups"]
        if (p := ROOT / "results" / f"{s['name']}.json").exists()}
if not data:
    raise SystemExit("no results yet")


def mcnemar(a, b):
    """Exact two-sided test on shared questions where two setups disagree."""
    right = {q["id"]: q["ok"] for q in a}
    shared = [q for q in b if q["id"] in right]
    won = sum(q["ok"] and not right[q["id"]] for q in shared)
    lost = sum(right[q["id"]] and not q["ok"] for q in shared)
    n = won + lost
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1
    return len(shared), sum(right[q["id"]] for q in shared), sum(q["ok"] for q in shared), won, lost, p


levels = CFG["speed"]["concurrency"]
print("| Setup | " + " | ".join(f"{c} clients, tok/s" for c in levels) + " | TTFT 1 / max, s | VRAM loaded / peak, GiB | RAM, GiB | Power, W | Load, s |")
print("|---" * (len(levels) + 6) + "|")
for name, d in data.items():
    if "speed" not in d:
        continue
    avail_c = sorted({r["clients"] for r in d["speed"]})
    med = lambda c, k: statistics.median(r[k] for r in d["speed"] if r["clients"] == c)
    cells = [f"{med(c, 'total_tok_s'):.1f}" if c in avail_c else "—" for c in levels]
    print(f"| {name} | " + " | ".join(cells)
          + f" | {med(avail_c[0], 'ttft_s'):.2f} / {med(avail_c[-1], 'ttft_s'):.1f}"
          + f" | {d['vram_loaded_mib'] / 1024:.2f} / {d['vram_peak_mib'] / 1024:.2f}"
          + f" | {d['ram_rss_mib'] / 1024:.1f}"
          + f" | {d['power_median_w']:.0f} | {d['ready_s']:.1f} |")
    bad = sum(r["short_outputs"] for r in d["speed"])
    if bad:
        print(f"  WARNING {name}: {bad} outputs were shorter than requested")

qual_names = [n for n, d in data.items() if "quality" in d]
if qual_names:
    ref = qual_names[0]
    print(f"\n| Setup | Correct / N | Accuracy | No answer | Cut off | Median thinking chars | Median output tokens | vs {ref} on shared N: won / lost (p) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for name in qual_names:
        q = data[name]["quality"]
        n_sh, ref_ok, cur_ok, won, lost, p = mcnemar(data[ref]["quality"], q)
        med_think = statistics.median(x["thinking_chars"] for x in q)
        med_tok = statistics.median(x["output_tokens"] for x in q)
        corr = sum(x["ok"] for x in q)
        print(f"| {name} | {corr} / {len(q)} | {100 * corr / len(q):.1f}% | {sum(x['got'] is None for x in q)} | "
              f"{sum(x['cut'] for x in q)} | {med_think:.0f} | {med_tok:.0f} | {cur_ok} vs {ref_ok} (+{won} / -{lost}, p={p:.3f}) |")
