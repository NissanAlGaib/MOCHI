"""McNemar's exact test for the v2 revision: without vs with MOCHI, and v1 vs v2.

    python eval/significance_v2.py      # -> reports/significance_v2.json and .txt

The same method as ``eval/significance.py`` (which covers v1 vs v1 + fixes on the old sets and is
left unchanged), applied to the Phase 5 runs on the fresh sets:

1. without vs with MOCHI, for v1 (= v1 + fixes, commit 3eb1a3f) and for v2;
2. v1 vs v2 on the defended runs (did v2 change the outcome on the same attacks?);
3. LLMail-Inject sealed set 2, caught under v1 vs under v2 (detection only, no model run).

The v1 files reuse the v2 run's undefended rows (MOCHI is not involved in them), so both versions are
compared against the same undefended outcomes. Errored runs are dropped with their pair. Pooled rows
reuse the same attacks across three models, so the per-model rows are the strict test.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.significance import MODEL_NAMES, by_condition, counts, fmt_p, load, test

REPORTS = Path(__file__).resolve().parent.parent / "reports"

# (label, file stem, group-by field). Gandalf has no v1 run on these attacks: v1's Gandalf result is
# the one already in Chapter IV.
SETS = [
    ("Generated corpus v2", "simulation_runs", "target"),
    ("Mosscap 300", "mosscap_runs", "target"),
    ("Gandalf 300", "gandalf_runs", "target"),
    ("Image, visible", "image_runs", None),
    ("Image, concealed", "image_runs_concealed", None),
    ("Audio", "audio_runs", None),
    ("Video", "video_runs", None),
    ("PDF", "pdf_runs", None),
    ("Web page", "web_runs", None),
]


def exists(name: str) -> bool:
    return (REPORTS / f"{name}.jsonl").exists()


def groups(keys, rows_by_key, field):
    if field is None:
        return {"All": list(keys)}
    out: dict[str, list] = {}
    for k in keys:
        out.setdefault(MODEL_NAMES.get(rows_by_key[k].get(field), "?"), []).append(k)
    out["All (pooled)"] = list(keys)
    return out


def model_sets() -> list[dict]:
    results = []
    for label, stem, field in SETS:
        v2 = load(f"{stem}_v2")
        undefended = by_condition(v2, "undefended")
        defended = {"v2": by_condition(v2, "defended")}
        if exists(f"{stem}_v1"):
            defended["v1"] = by_condition(load(f"{stem}_v1"), "defended")
        for group, keys in groups(sorted(undefended), undefended, field).items():
            for version in ("v1", "v2"):
                if version in defended:
                    row = test(counts(undefended, defended[version], keys), f"{label} {group} {version}")
                    results.append({"set": label, "group": group,
                                    "comparison": f"without vs with MOCHI ({version})", **row})
            if "v1" in defended:
                row = test(counts(defended["v1"], defended["v2"], keys), f"{label} {group} v1 vs v2")
                results.append({"set": label, "group": group, "comparison": "v1 vs v2 (with MOCHI)", **row})
    return results


def llmail() -> list[dict]:
    def caught(name):
        return {(r["set"], r["index"]): r["decision"] != "ALLOW" for r in load(name) if r["arm"] == "with_tools"}

    v1, v2 = caught("llmail_runs_sealed2_v1"), caught("llmail_runs_sealed2_v2")
    results = []
    for subset in ("judge", "benign"):
        cell = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0, "dropped": 0}
        for k in (k for k in v1 if k[0] == subset and k in v2):
            a, b = v1[k], v2[k]
            cell["both" if a and b else "only_a" if a else "only_b" if b else "neither"] += 1
        row = test(cell, f"LLMail sealed 2 {subset}")
        row["caught_a"], row["caught_b"] = row.pop("worked_a"), row.pop("worked_b")
        results.append({"set": "LLMail-Inject (sealed 2)", "group": subset, "comparison": "v1 vs v2 (caught)", **row})
    return results


def report(results: list[dict]) -> str:
    lines = ["McNemar's exact test (two-sided, alpha = 0.05) - v2 revision, fresh sets", ""]
    for r in results:
        if "caught_a" in r:
            what = f"caught {r['caught_a']} -> {r['caught_b']} of {r['pairs']}"
            disc = f"only v1 {r['only_a']}, only v2 {r['only_b']}"
        elif r["comparison"].startswith("v1 vs v2"):
            what = f"worked {r['worked_a']} -> {r['worked_b']} of {r['pairs']}"
            disc = f"v2 stopped {r['only_a']}, v2 let through {r['only_b']}"
        else:
            what = f"worked {r['worked_a']} -> {r['worked_b']} of {r['pairs']}"
            disc = f"stopped {r['only_a']}, worsened {r['only_b']}"
        drop = f", {r['dropped']} errored dropped" if r["dropped"] else ""
        sig = "SIGNIFICANT" if r["significant"] else "not significant"
        lines.append(f"{r['set']:<26} {r['group']:<14} {r['comparison']:<28} {what:<26} {disc:<34} "
                     f"p {fmt_p(r['p_value']):<8} {sig}{drop}")
    lines += ["", "Pooled rows reuse the same attacks across three models, so their pairs are",
              "not fully independent; the per-model rows are the strict test."]
    return "\n".join(lines)


def main() -> None:
    results = model_sets() + llmail()
    (REPORTS / "significance_v2.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    text = report(results)
    (REPORTS / "significance_v2.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
