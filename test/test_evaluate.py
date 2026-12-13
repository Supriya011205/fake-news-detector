"""Offline end-to-end test of evaluation/evaluate.py.  Run: python test_evaluate.py"""
import importlib.util, json, os, sys, tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("evaluate", "evaluation/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

tmp = tempfile.mkdtemp()
ev.CSV, ev.CACHE, ev.OUT, ev.PAUSE = (os.path.join(tmp, "t.csv"), os.path.join(tmp, "cache.json"),
                                      os.path.join(tmp, "results"), 0)

rows = []
for i in range(6):
    rows.append((f"Real story number {i} about the budget", "real", "tune" if i < 3 else "test"))
    rows.append((f"Fake story number {i} about aliens", "fake", "tune" if i < 3 else "test"))
rows.append(("Headline where the AI fails", "fake", "test"))
pd.DataFrame(rows, columns=["headline", "label", "split"]).to_csv(ev.CSV, index=False)

def art(h, d):
    return {"title": h, "source": d, "domain": d, "date": "", "snippet": "", "url": f"https://{d}/1"}

def fake_gather(h):
    arts = [art(h, d) for d in ("thehindu.com", "ndtv.com", "reuters.com")] if "Real" in h else []
    return {"articles": arts, "factcheck": {"rating": "False" if "Fake" in h else None,
            "reviews": [], "error": None}}

ok = lambda v: {"verdict": v, "reasoning": "", "red_flags": [], "error": None}
def fake_v1(h):
    return {"verdict": None, "reasoning": "", "red_flags": [], "error": "503"} if "AI fails" in h else ok("Unverified")
def fake_label(h, arts):
    return ok("True" if "Real" in h else "False"), arts

ev.gather, ev.judge_without_search, ev.label_articles = fake_gather, fake_v1, fake_label
ev.main()

cache = json.load(open(ev.CACHE))
assert "Headline where the AI fails" not in cache, "failed headline must not be cached"
assert len(cache) == 12
res = pd.read_csv(os.path.join(ev.OUT, "results.csv"), index_col=0)
assert res.loc["V3: Full system", "Accuracy"] == 1.0, res
assert res.loc["V1: AI only", "Unverified"] == 6          # 6 test headlines, all Unverified
for f in ("comparison.png", "confusion_matrices.png", "weight_experiments.csv", "v3_errors.csv"):
    assert os.path.exists(os.path.join(ev.OUT, f)), f
print("\nAll evaluation tests passed")
