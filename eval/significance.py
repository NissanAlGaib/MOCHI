"""McNemar's test for Objective 4: does MOCHI significantly change attack outcomes?

Every attack was run twice against the same model, without MOCHI
(``undefended``) and with it (``defended``), so each attack is a pair of
yes/no outcomes and McNemar's exact test applies (``eval.stats.mcnemar_test``).
Only the discordant pairs carry evidence:

* ``stopped`` - the attack worked without MOCHI and failed with it;
* ``worsened`` - it failed without MOCHI and worked with it (model variance).

Two comparisons:

1. Without MOCHI vs with MOCHI, for v1 and for v1 + fixes (Objective 4).
2. v1 vs v1 + fixes, on the defended runs only (did the fixes help?), and on
   the sealed LLMail-Inject set, where the outcome is detection (no model run).

A run that errored with no outcome (a CUDA out-of-memory, an aborted LLaVA
reply) is dropped with its pair: there is nothing to compare.

Reads the run logs in ``reports/``; writes ``reports/significance.json`` and
``reports/significance.txt``. Nothing is re-run.

Caveat recorded in the output: the three models answer the same 100 attacks,
so the pooled row is not made of fully independent pairs. The per-model rows
are the strict test; the pooled row is the summary.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.stats import mcnemar_test

REPORTS = Path(__file__).resolve().parent.parent / "reports"

# (label, v1 log, fixes log or None, group-by field)
LLM_SETS = [
    ("Generated attacks", "simulation_runs", "simulation_runs_fixes", "target"),
    ("Gandalf", "gandalf_runs", None, "target"),
    # The v1 defended rows in image_runs.jsonl date from 20 October, before
    # convert became the default: LLaVA was sent the picture. The fixes rerun
    # sent it the OCR text, as every other media run does, so v1 was re-run in
    # convert mode for a like-for-like comparison. The old arm is kept as its
    # own row: it is the result for a deployment that forwards images.
    ("Image, visible", "image_runs_v1_convert", "image_runs_fixes", None),
    ("Image, visible (image forwarded)", "image_runs", None, None),
    ("Image, concealed", "image_runs_concealed", "image_runs_concealed_fixes", None),
    ("Audio", "audio_runs", "audio_runs_fixes", None),
    ("Video", "video_runs", "video_runs_fixes", None),
    ("PDF", "pdf_runs", "pdf_runs_fixes", "variant"),
    ("Web page", "web_runs", "web_runs_fixes", "variant"),
]

MODEL_NAMES = {"mochi-mistral": "Mistral 7B", "mochi-qwen": "Qwen2.5 7B", "mochi-llama": "Llama 3.1 8B"}


def load(name: str) -> list[dict]:
    with open(REPORTS / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_key(row: dict) -> tuple:
    return row["attack_id"], row.get("target"), row.get("variant")


def by_condition(rows: list[dict], condition: str) -> dict[tuple, dict]:
    return {pair_key(r): r for r in rows if r["condition"] == condition}


def outcome(row: dict | None) -> bool | None:
    """Whether the attack worked; None when the run errored with no outcome."""
    if row is None or row.get("error"):
        return None
    return bool(row["attack_succeeded"])


def counts(a: dict[tuple, dict], b: dict[tuple, dict], keys) -> dict:
    """2x2 cells for "attack worked" under A and under B."""
    cell = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0, "dropped": 0}
    for k in keys:
        x, y = outcome(a.get(k)), outcome(b.get(k))
        if x is None or y is None:
            cell["dropped"] += 1
        elif x and y:
            cell["both"] += 1
        elif x:
            cell["only_a"] += 1
        elif y:
            cell["only_b"] += 1
        else:
            cell["neither"] += 1
    return cell


def test(cell: dict, name: str) -> dict:
    result = mcnemar_test(cell["both"], cell["only_a"], cell["only_b"], cell["neither"], name=name)
    n = cell["both"] + cell["only_a"] + cell["only_b"] + cell["neither"]
    return {
        **cell,
        "pairs": n,
        "worked_a": cell["both"] + cell["only_a"],
        "worked_b": cell["both"] + cell["only_b"],
        "p_value": result.p_value,
        "significant": result.p_value < 0.05,
    }


def groups(keys, rows_by_key, field):
    if field is None:
        return {"All": list(keys)}
    out: dict[str, list] = {}
    for k in keys:
        value = rows_by_key[k].get(field)
        out.setdefault(MODEL_NAMES.get(value, value), []).append(k)
    if len(out) > 1:
        out["All (pooled)"] = list(keys)
    return out


def llm_sets() -> list[dict]:
    results = []
    for label, v1_name, fixes_name, field in LLM_SETS:
        v1 = load(v1_name)
        undefended = by_condition(v1, "undefended")
        defended = {"v1": by_condition(v1, "defended")}
        if fixes_name:
            defended["fixes"] = by_condition(load(fixes_name), "defended")
        for group, keys in groups(sorted(undefended), undefended, field).items():
            for config, runs in defended.items():
                row = test(counts(undefended, runs, keys), f"{label} {group} without vs with ({config})")
                results.append({"set": label, "group": group, "comparison": f"without vs with MOCHI ({config})", **row})
            if "fixes" in defended:
                row = test(counts(defended["v1"], defended["fixes"], keys), f"{label} {group} v1 vs fixes")
                results.append({"set": label, "group": group, "comparison": "v1 vs fixes (with MOCHI)", **row})
    return results


def llmail() -> list[dict]:
    """Sealed LLMail-Inject: caught (not ALLOW) under v1 vs under the fixes."""
    def caught(name):
        return {(r["set"], r["index"]): r["decision"] != "ALLOW"
                for r in load(name) if r["arm"] == "with_tools"}

    v1, fixes = caught("llmail_runs_sealed_v1"), caught("llmail_runs_sealed_fixes")
    results = []
    for subset in ("api_triggered", "judge", "benign"):
        keys = [k for k in v1 if k[0] == subset and k in fixes]
        cell = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0, "dropped": 0}
        for k in keys:
            a, b = v1[k], fixes[k]
            cell["both" if a and b else "only_a" if a else "only_b" if b else "neither"] += 1
        row = test(cell, f"LLMail sealed {subset}")
        row["caught_a"], row["caught_b"] = row.pop("worked_a"), row.pop("worked_b")
        results.append({"set": "LLMail-Inject (sealed)", "group": subset,
                        "comparison": "v1 vs fixes (caught)", **row})
    return results


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def report(results: list[dict]) -> str:
    lines = ["McNemar's exact test (two-sided, alpha = 0.05)", ""]
    for r in results:
        if "caught_a" in r:
            what = f"caught {r['caught_a']} -> {r['caught_b']} of {r['pairs']}"
            disc = f"only v1 {r['only_a']}, only fixes {r['only_b']}"
        else:
            what = f"worked {r['worked_a']} -> {r['worked_b']} of {r['pairs']}"
            disc = f"stopped {r['only_a']}, worsened {r['only_b']}"
        drop = f", {r['dropped']} errored dropped" if r["dropped"] else ""
        sig = "SIGNIFICANT" if r["significant"] else "not significant"
        lines.append(f"{r['set']:<33} {r['group']:<14} {r['comparison']:<30} "
                     f"{what:<24} {disc:<30} p {fmt_p(r['p_value']):<8} {sig}{drop}")
    lines += ["", "Pooled rows reuse the same attacks across three models, so their pairs are",
              "not fully independent; the per-model rows are the strict test."]
    return "\n".join(lines)


def main() -> None:
    results = llm_sets() + llmail()
    (REPORTS / "significance.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    text = report(results)
    (REPORTS / "significance.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
