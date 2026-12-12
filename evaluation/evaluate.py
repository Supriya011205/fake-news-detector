"""
Module 8: Evaluation

Runs the labelled headlines in test_headlines.csv through three versions:
    V1  AI only (no search)
    V2  search + AI
    V3  full system (search + AI + fact-check + our scoring formula)
and reports accuracy, precision, recall, F1 and confusion matrices.

CSV columns:  headline, label (real/fake)            [required]
              split (tune/test)                      [recommended]

Why "split": the weights are tuned on the 'tune' rows and the final numbers
are reported on the 'test' rows, so the results are not inflated by tuning on
the same headlines we report on. Suggested: 60 tune rows, 40 test rows.

Run from the project folder:   python evaluation/evaluate.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ai_judge import judge_without_search
from pipeline import gather, label_articles
from scoring import WEIGHTS, compute_score

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "test_headlines.csv")
CACHE = os.path.join(HERE, "cache.json")   # delete it if you change prompts or code
OUT = os.path.join(HERE, "results")
PAUSE = 5  # seconds between AI calls (free-tier rate limit)

WEIGHT_SETS = {
    "Default (0.35/0.25/0.25/0.15)": WEIGHTS,
    "Evidence-heavy": {"trusted": 0.40, "count": 0.30, "ai": 0.20, "factcheck": 0.10},
    "AI-heavy": {"trusted": 0.20, "count": 0.15, "ai": 0.50, "factcheck": 0.15},
    "Equal": {"trusted": 0.25, "count": 0.25, "ai": 0.25, "factcheck": 0.25},
}


def load_cache() -> dict:
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def collect(headline: str, cache: dict):
    """
    Run search, AI (with and without search) and fact-check once per headline.
    Returns (data, problem). If any step failed, data is None and NOTHING is
    cached, so running the script again retries that headline.
    """
    if headline in cache:
        return cache[headline], None

    g = gather(headline)
    v1 = judge_without_search(headline)
    time.sleep(PAUSE)
    v2, scored_articles = label_articles(headline, g["articles"])
    time.sleep(PAUSE)

    for name, step in (("AI without search", v1), ("AI with search", v2),
                       ("fact-check", g["factcheck"])):
        if step["error"]:
            return None, f"{name} failed: {step['error']}"

    # articles are saved WITH Gemini's labels, so weight experiments need no new calls
    data = {"articles": scored_articles, "v1": v1["verdict"], "v2": v2["verdict"],
            "fact": g["factcheck"]["rating"]}
    cache[headline] = data
    save_cache(cache)
    return data, None


def to_label(verdict: str) -> str:
    """Only a clear 'True' counts as real. Anything else (False, Misleading,
    Unverified) counts as fake. Unverified is also counted separately below."""
    return "real" if verdict == "True" else "fake"


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label="fake", average="binary", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1": f1}


def pick(items: list, mask: list) -> list:
    return [x for x, keep in zip(items, mask) if keep]


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["fake", "real"])].reset_index(drop=True)
    print(f"Testing {len(df)} headlines ({(df.label == 'fake').sum()} fake, "
          f"{(df.label == 'real').sum()} real)\n")

    cache = load_cache()
    keep, data, skipped = [], [], []
    for i, h in enumerate(df["headline"].tolist()):
        print(f"[{i + 1}/{len(df)}] {h[:70]}")
        d, problem = collect(h, cache)
        if d is None:
            print(f"    SKIPPED - {problem}")
            skipped.append(h)
            continue
        keep.append(i)
        data.append(d)

    if skipped:
        print(f"\n!! {len(skipped)} headline(s) skipped because a step failed. "
              "They are NOT counted as right or wrong. Run the script again to retry them.")
    if not data:
        raise SystemExit("Nothing to evaluate: every headline failed. Check your API keys.")
    df = df.loc[keep].reset_index(drop=True)

    # Tune / test split
    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower()
        test_mask = (df["split"] == "test").tolist()
        tune_mask = (df["split"] == "tune").tolist()
        if not any(test_mask) or not any(tune_mask):
            raise SystemExit("The 'split' column needs both 'tune' and 'test' rows.")
    else:
        print("\n!! No 'split' column: weights are tuned and results reported on the SAME "
              "headlines, so the numbers are optimistic. Add a split column (tune/test).")
        test_mask = tune_mask = [True] * len(df)

    headlines = df["headline"].tolist()
    y_all = df["label"].tolist()
    v1 = [d["v1"] for d in data]
    v2 = [d["v2"] for d in data]
    v3 = [compute_score(h, d["articles"], ai_verdict=d["v2"], factcheck_rating=d["fact"])["verdict"]
          for h, d in zip(headlines, data)]

    # ---- Final results: test rows only ----
    y_true = pick(y_all, test_mask)
    versions = {"V1: AI only": pick(v1, test_mask),
                "V2: Search + AI": pick(v2, test_mask),
                "V3: Full system": pick(v3, test_mask)}
    table = {}
    for name, verdicts in versions.items():
        table[name] = metrics(y_true, [to_label(v) for v in verdicts])
        table[name]["Unverified"] = sum(v == "Unverified" for v in verdicts)
    results = pd.DataFrame(table).T.round(3)
    print(f"\n=== Results on {len(y_true)} test headlines ===")
    print(results)
    results.to_csv(os.path.join(OUT, "results.csv"))

    # Bar chart
    results[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    plt.title("V1 vs V2 vs V3")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "comparison.png"), dpi=150)
    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, verdicts) in zip(axes, versions.items()):
        cm = confusion_matrix(y_true, [to_label(v) for v in verdicts], labels=["fake", "real"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks([0, 1], ["pred fake", "pred real"])
        ax.set_yticks([0, 1], ["true fake", "true real"])
        for a in range(2):                 # a = row (true label), b = column (predicted)
            for b in range(2):
                ax.text(b, a, int(cm[a][b]), ha="center", va="center", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=150)
    plt.close()

    # ---- Weight experiments: tune rows only (no extra API calls) ----
    tune_true = pick(y_all, tune_mask)
    rows = []
    for name, w in WEIGHT_SETS.items():
        pred = [to_label(compute_score(h, d["articles"], ai_verdict=d["v2"],
                                       factcheck_rating=d["fact"], weights=w)["verdict"])
                for h, d, keep_row in zip(headlines, data, tune_mask) if keep_row]
        m = metrics(tune_true, pred)
        rows.append({"Weights": name, "Accuracy": m["Accuracy"], "F1": m["F1"]})
    wtable = pd.DataFrame(rows).round(3)
    print(f"\n=== Weight experiments (V3) on {len(tune_true)} tune headlines ===")
    print(wtable.to_string(index=False))
    wtable.to_csv(os.path.join(OUT, "weight_experiments.csv"), index=False)

    # ---- Wrong answers (test rows) for the error analysis ----
    errors = df[test_mask].copy()
    errors["V3_verdict"] = pick(v3, test_mask)
    errors = errors[[to_label(v) != t for v, t in zip(errors["V3_verdict"], errors["label"])]]
    errors.to_csv(os.path.join(OUT, "v3_errors.csv"), index=False)
    print(f"\nSaved charts and tables in {OUT}")


if __name__ == "__main__":
    main()