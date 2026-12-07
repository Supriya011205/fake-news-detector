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
ai_judge.call_gemini = lambda p: '{"verdict": "Misleading", "reasoning": "Numbers differ.", "red_flags": ["numbers differ"]}'
r = ai_judge.judge("Test headline", [{"source": "The Hindu", "title": "t", "snippet": "s", "date": ""}])
assert r["verdict"] == "Misleading"

# 5. judge() survives an API failure and returns verdict None
def boom(p):
    raise RuntimeError("429 quota exceeded")
ai_judge.call_gemini = boom
ai_judge.time.sleep = lambda s: None
r = ai_judge.judge("Test headline", [])
assert r["verdict"] is None and "429" in r["error"]

# 6. Prompt contains headline and evidence
p = ai_judge.build_prompt("H1", [{"source": "NDTV", "title": "T1", "snippet": "S1", "date": "d"}])
assert "H1" in p and "NDTV" in p and "T1" in p

print("All AI judge tests passed")