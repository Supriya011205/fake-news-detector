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

import itertools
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
import scoring
from scoring import WEIGHTS, compute_score

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "test_headlines.csv")
CACHE = os.path.join(HERE, "cache.json")   # delete it if you change prompts or code
OUT = os.path.join(HERE, "results")
PAUSE = 5  # seconds between AI calls (free-tier rate limit)

# The first design of the formula, kept here so results can always be compared with it.
ORIGINAL_WEIGHTS = {"trusted": 0.35, "count": 0.25, "ai": 0.25, "factcheck": 0.15}
ORIGINAL_SETTINGS = {"MIN_SUPPORTING": 2, "MIN_DEBUNK": 1, "TRUE_MIN": 70,
                     "TRUSTED_FULL": 3, "COUNT_FULL": 8}

WEIGHT_SETS = {
    "Original (0.35/0.25/0.25/0.15)": ORIGINAL_WEIGHTS,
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
    if g.get("search_errors"):  # e.g. Google News 429: the evidence would be incomplete
        return None, "search failed: " + "; ".join(g["search_errors"])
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
    # V3 with the settings currently in scoring.py (the tuned ones)
    v3 = [compute_score(h, d["articles"], ai_verdict=d["v2"], factcheck_rating=d["fact"])["verdict"]
          for h, d in zip(headlines, data)]
    # V3 with the first design (weights 0.35/0.25/0.25/0.15, True from 70) for comparison
    current = {k: getattr(scoring, k) for k in ORIGINAL_SETTINGS}
    try:
        for key, val in ORIGINAL_SETTINGS.items():
            setattr(scoring, key, val)
        v3_original = [compute_score(h, d["articles"], ai_verdict=d["v2"],
                                     factcheck_rating=d["fact"],
                                     weights=ORIGINAL_WEIGHTS)["verdict"]
                       for h, d in zip(headlines, data)]
    finally:
        for key, val in current.items():
            setattr(scoring, key, val)

    # ---- Final results: test rows only ----
    y_true = pick(y_all, test_mask)
    versions = {"V1: AI only": pick(v1, test_mask),
                "V2: Search + AI": pick(v2, test_mask),
                "V3: Full system": pick(v3, test_mask),
                "V3: first design": pick(v3_original, test_mask)}
    table = {}
    for name, verdicts in versions.items():
        table[name] = metrics(y_true, [to_label(v) for v in verdicts])
        table[name]["Unverified"] = sum(v == "Unverified" for v in verdicts)
    results = pd.DataFrame(table).T.round(3)
    print(f"\n=== Results on {len(y_true)} test headlines ===")
    print(results)
    results.to_csv(os.path.join(OUT, "results.csv"))

    # Bar chart
    results[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(9, 5), ylim=(0, 1.08))
    plt.title("Comparison of the four versions on the test headlines")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)  # under the chart
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(1, len(versions), figsize=(4 * len(versions), 4))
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

    # ---- Scoring-setting experiments: tune rows only (no extra API calls) ----
    # Tries combinations of the main settings in scoring.py. Pick a setting using
    # THESE numbers only, put it in scoring.py, then run this script again once and
    # report the test numbers. Never choose settings by looking at the test rows.
    grid = {
        "MIN_SUPPORTING": [2, 1],   # fewer supporting articles than this -> Unverified
        "MIN_DEBUNK": [1, 2],       # contradicting articles needed before the cap applies
        "TRUE_MIN": [70, 60],       # score needed for "True"
        "TRUSTED_FULL": [3, 2],     # trusted outlets needed for a full trusted score
        "COUNT_FULL": [8, 5],       # outlets needed for a full count score
    }
    defaults = {k: ORIGINAL_SETTINGS[k] for k in grid}   # "Changes" = distance from the first design
    current = {k: getattr(scoring, k) for k in grid}     # put these back afterwards
    default_weights = next(iter(WEIGHT_SETS))
    tune_items = [(h, d) for h, d, k in zip(headlines, data, tune_mask) if k]
    grid_rows = []
    try:
        for w_name, w in WEIGHT_SETS.items():
            for combo in itertools.product(*grid.values()):
                cfg = dict(zip(grid, combo))
                for key, val in cfg.items():
                    setattr(scoring, key, val)
                pred = [to_label(compute_score(h, d["articles"], ai_verdict=d["v2"],
                                               factcheck_rating=d["fact"], weights=w)["verdict"])
                        for h, d in tune_items]
                m = metrics(tune_true, pred)
                changes = sum(cfg[k] != defaults[k] for k in grid) + (w_name != default_weights)
                grid_rows.append({"Weights": w_name.split(" (")[0], **cfg,
                                  "Accuracy": m["Accuracy"], "F1": m["F1"], "Changes": changes})
    finally:
        for key, val in current.items():         # always put the settings from scoring.py back
            setattr(scoring, key, val)
    gtable = (pd.DataFrame(grid_rows)
              .sort_values(["Accuracy", "F1", "Changes"], ascending=[False, False, True])
              .reset_index(drop=True).round(3))
    gtable.to_csv(os.path.join(OUT, "scoring_experiments.csv"), index=False)
    default_row = gtable[(gtable["Changes"] == 0)]
    print(f"\n=== Scoring-setting experiments (V3) on {len(tune_true)} tune headlines: top 8 ===")
    print(gtable.head(8).to_string(index=False))
    print("\nFirst design (nothing changed):")
    print(default_row.to_string(index=False))
    print("\nChoose a row near the top with FEW changes (Changes column). One tune headline "
          f"is worth about {100 / max(len(tune_true), 1):.1f} points, so differences smaller "
          "than 2 headlines are noise.")

    # ---- Wrong answers (test rows) for the error analysis ----
    errors = df[test_mask].copy()
    errors["V3_verdict"] = pick(v3, test_mask)
    errors = errors[[to_label(v) != t for v, t in zip(errors["V3_verdict"], errors["label"])]]
    errors.to_csv(os.path.join(OUT, "v3_errors.csv"), index=False)
    print(f"\nSaved charts and tables in {OUT}")


if __name__ == "__main__":
    main()