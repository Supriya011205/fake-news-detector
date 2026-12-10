"""
Module 5: AI Judge Module

Sends the headline and the evidence (articles from search.py) to Gemini and
gets back a verdict, a short reasoning and red flags.

Gemini only READS the evidence. It is told not to use its own memory, so the
verdict stays tied to the live sources.

Returns a dict:
    {
        "verdict":   "True" | "Misleading" | "False" | "Unverified" | None,
        "reasoning": short explanation,
        "red_flags": [list of short strings],
        "error":     None, or a message if the AI call failed
    }
verdict=None means "AI not available"; scoring.py then leaves the AI part out.
"""

import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# If you get a model error, check ai.google.dev for the current free model name
MODEL = "gemini-2.5-flash"

_VERDICTS = {"TRUE": "True", "FALSE": "False",
             "MISLEADING": "Misleading", "UNVERIFIED": "Unverified"}

_SHAPE = """Return ONLY JSON in this shape:
{"verdict": "TRUE" | "FALSE" | "MISLEADING" | "UNVERIFIED",
 "reasoning": "2-4 simple sentences",
 "red_flags": ["short items, may be empty"]}"""

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


def _ask(prompt: str) -> dict:
    """Call Gemini (with retries) and return a clean dict."""
    last_error = ""
    for attempt in range(3):
        try:
            resp = _get_client().models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.2),
            )
            data = json.loads(resp.text)
            return {
                "verdict": _VERDICTS.get(str(data.get("verdict", "")).strip().upper(), "Unverified"),
                "reasoning": data.get("reasoning", ""),
                "red_flags": data.get("red_flags", []) or [],
            }
        except Exception as e:
            last_error = str(e)
            time.sleep(15 * (attempt + 1))  # wait longer each time (rate limits)
    return {"verdict": "Unverified",
            "reasoning": f"AI judgement failed: {last_error}",
            "red_flags": []}


def judge_headline(headline: str, articles: list) -> dict:
    """Judge the headline using the news articles as evidence (search + AI)."""
    if not articles:
        return {"verdict": "Unverified",
                "reasoning": "No recent news coverage was found for this headline.",
                "red_flags": []}

    evidence = "\n".join(
        f"- [{a.get('source', '')}] {a.get('title', '')} ({a.get('date', '')}) {a.get('snippet', '')}"
        for a in articles[:15]
    )
    prompt = (
        "You are a fact-checking assistant.\n"
        f'Headline to check: "{headline}"\n\n'
        "Judge the headline ONLY using the live news evidence below.\n"
        "- Many credible outlets confirm it -> TRUE\n"
        "- Articles say it is false, fake or a hoax -> FALSE\n"
        "- Partly true, exaggerated or missing context -> MISLEADING\n"
        "- Little or no coverage -> UNVERIFIED\n\n"
        f"EVIDENCE:\n{evidence}\n\n{_SHAPE}"
    )
    return _ask(prompt)


def judge_without_search(headline: str) -> dict:
    """AI only, no news search. Used as version V1 (like plain ChatGPT)."""
    prompt = (
        "You are a fact-checking assistant. Use only your own knowledge.\n"
        f'Is this news headline true? "{headline}"\n'
        "If you are not sure, answer UNVERIFIED.\n\n" + _SHAPE
    )
    return _ask(prompt)


if __name__ == "__main__":
    from search import search_news
    h = "India wins cricket match"
    print(judge_headline(h, search_news(h)))