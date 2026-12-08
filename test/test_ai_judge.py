"""Offline tests for ai_judge.py (no internet or key needed).  Run: python test_ai_judge.py"""

import ai_judge

# 1. Clean JSON
r = ai_judge.parse_response('{"verdict": "true", "reasoning": "Three outlets report it.", "red_flags": []}')
assert r["verdict"] == "True" and r["error"] is None

# 2. JSON wrapped in a markdown code fence
r = ai_judge.parse_response('```json\n{"verdict": "False", "reasoning": "x", "red_flags": ["a"]}\n```')
assert r["verdict"] == "False" and r["red_flags"] == ["a"]

# 3. Bad verdict / no JSON are rejected
for bad in ['{"verdict": "Maybe"}', "I think it is true", ""]:
    try:
        ai_judge.parse_response(bad)
        raise SystemExit(f"should have failed: {bad!r}")
    except ValueError:
        pass

# 4. judge() works with a fake Gemini
ai_judge.call_gemini = lambda p, m=None: '{"verdict": "Misleading", "reasoning": "Numbers differ.", "red_flags": ["numbers differ"]}'
r = ai_judge.judge("Test headline", [{"source": "The Hindu", "title": "t", "snippet": "s", "date": ""}])
assert r["verdict"] == "Misleading"

# 5. judge() survives an API failure and returns verdict None
calls = []
def boom(p, m=None):
    calls.append(m)
    raise RuntimeError("429 quota exceeded")
ai_judge.call_gemini = boom
ai_judge.time.sleep = lambda s: None
r = ai_judge.judge("Test headline", [])
assert r["verdict"] is None and "429" in r["error"]
assert len(calls) == ai_judge.MAX_TRIES            # temporary error: all tries used

# 5b. a 503 that clears on the 3rd try is recovered
state = {"n": 0}
def flaky(p, m=None):
    state["n"] += 1
    if state["n"] < 3:
        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand")
    return '{"verdict": "True", "reasoning": "ok", "red_flags": []}'
ai_judge.call_gemini = flaky
r = ai_judge.judge("Test headline", [])
assert r["verdict"] == "True" and state["n"] == 3

# 5c. a permanent error (wrong model) is NOT retried
calls.clear()
def notfound(p, m=None):
    calls.append(m)
    raise RuntimeError("404 NOT_FOUND model is no longer available")
ai_judge.call_gemini = notfound
r = ai_judge.judge("Test headline", [])
assert len(calls) == 1 and "GEMINI_MODEL" in r["error"]

# 5d. fallback model is used on the later tries
calls.clear()
ai_judge.FALLBACK_MODEL = "backup-model"
ai_judge.call_gemini = boom
ai_judge.judge("Test headline", [])
assert calls[:2] == [None, None] or calls[0] == ai_judge.MODEL
assert calls[2] == "backup-model" and calls[3] == "backup-model"
ai_judge.FALLBACK_MODEL = ""

# 6. Prompt contains headline and evidence
p = ai_judge.build_prompt("H1", [{"source": "NDTV", "title": "T1", "snippet": "S1", "date": "d"}])
assert "H1" in p and "NDTV" in p and "T1" in p

print("All AI judge tests passed")