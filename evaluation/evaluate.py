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

from ai_judge import judge_headline, judge_without_search
from factcheck import check_factcheck
from scoring import WEIGHTS, compute_score, filter_recent
from search import search_news

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "test_headlines.csv")
CACHE = os.path.join(HERE, "cache.json")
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


def collect(headline: str, cache: dict) -> dict:
    """Run search, AI (with and without search) and fact-check once per headline."""
    if headline in cache:
        return cache[headline]
    articles, _ = filter_recent(search_news(headline))
    v1 = judge_without_search(headline)["verdict"]
    time.sleep(PAUSE)
    v2 = judge_headline(headline, articles)["verdict"]
    time.sleep(PAUSE)
    fact = check_factcheck(headline)["rating"]
    cache[headline] = {"articles": articles, "v1": v1, "v2": v2, "fact": fact}
    save_cache(cache)
    return cache[headline]


def to_label(verdict: str) -> str:
    """Only a clear 'True' counts as real. Anything else counts as fake."""
    return "real" if verdict == "True" else "fake"


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label="fake", average="binary", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Precision": p, "Recall": r, "F1": f1}


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["fake", "real"])].reset_index(drop=True)
    print(f"Testing {len(df)} headlines ({(df.label == 'fake').sum()} fake, "
          f"{(df.label == 'real').sum()} real)\n")

    cache = load_cache()
    data = []
    for i, row in df.iterrows():
        h = row["headline"]
        print(f"[{i + 1}/{len(df)}] {h[:70]}")
        data.append(collect(h, cache))

    y_true = df["label"].tolist()
    v1 = [d["v1"] for d in data]
    v2 = [d["v2"] for d in data]
    v3 = [compute_score(h, d["articles"], ai_verdict=d["v2"], factcheck_rating=d["fact"])["verdict"]
          for h, d in zip(df["headline"], data)]

    versions = {"V1: AI only": v1, "V2: Search + AI": v2, "V3: Full system": v3}
    table = {}
    for name, verdicts in versions.items():
        table[name] = metrics(y_true, [to_label(v) for v in verdicts])
        table[name]["Unverified"] = sum(v == "Unverified" for v in verdicts)
    results = pd.DataFrame(table).T.round(3)
    print("\n=== Results ===")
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
        for (a, b), val in pd.DataFrame(cm).stack().items():
            ax.text(b, a, val, ha="center", va="center", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=150)
    plt.close()

    # Weight experiments (no extra API calls)
    rows = []
    for name, w in WEIGHT_SETS.items():
        pred = [to_label(compute_score(h, d["articles"], ai_verdict=d["v2"],
                                       factcheck_rating=d["fact"], weights=w)["verdict"])
                for h, d in zip(df["headline"], data)]
        m = metrics(y_true, pred)
        rows.append({"Weights": name, "Accuracy": m["Accuracy"], "F1": m["F1"]})
    wtable = pd.DataFrame(rows).round(3)
    print("\n=== Weight experiments (V3) ===")
    print(wtable.to_string(index=False))
    wtable.to_csv(os.path.join(OUT, "weight_experiments.csv"), index=False)

    # Wrong answers for the error analysis
    errors = df.copy()
    errors["V3_verdict"] = v3
    errors = errors[[to_label(v) != t for v, t in zip(v3, y_true)]]
    errors.to_csv(os.path.join(OUT, "v3_errors.csv"), index=False)
    print(f"\nSaved charts and tables in {OUT}")


if __name__ == "__main__":
    main()