"""Offline tests for search.py: retry on 429, error reporting, 'no results' is not a failure."""
import search

RSS = b"""<?xml version='1.0'?><rss version='2.0'><channel><title>t</title>
<item><title>RBI raises repo rate - The Hindu</title><link>https://news.google.com/x1</link>
<pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate><source url="https://www.thehindu.com">The Hindu</source></item>
</channel></rss>"""


class Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


search.RETRY_WAITS = (0.01, 0.01)          # do not wait in tests


class NoResultsDDGS:
    def __init__(self, *a, **k): pass
    def news(self, *a, **k): raise Exception("No results found.")


class BrokenDDGS:
    def __init__(self, *a, **k): pass
    def news(self, *a, **k): raise Exception("timed out")


# 1. Google answers 429 twice, then works -> article found, no error reported
calls = []
def flaky_get(url, **kw):
    calls.append(url)
    return Resp(429) if len(calls) < 3 else Resp(200, RSS)
search.requests.get = flaky_get
search.DDGS = NoResultsDDGS
errors = []
found = search.search_news("RBI raises repo rate", errors=errors)
assert len(found) == 1 and found[0]["domain"] == "thehindu.com", found
assert errors == [] and len(calls) == 3, (errors, calls)
print("OK  retries after 429 and succeeds; 'No results found' is not an error")

# 2. Google keeps answering 429 -> failure is reported
search.requests.get = lambda url, **kw: Resp(429)
errors = []
found = search.search_news("RBI raises repo rate", errors=errors)
assert found == [] and len(errors) == 1 and "Google News" in errors[0] and "429" in errors[0], errors
print("OK  persistent 429 is reported in errors")

# 3. A real DuckDuckGo failure is reported too
search.requests.get = lambda url, **kw: Resp(200, RSS)
search.DDGS = BrokenDDGS
errors = []
found = search.search_news("RBI raises repo rate", errors=errors)
assert len(found) == 1 and len(errors) == 1 and "DuckDuckGo" in errors[0], errors
print("OK  real DuckDuckGo failure is reported")

# 4. Works without passing `errors` (old call style)
assert len(search.search_news("RBI raises repo rate")) == 1
print("All search tests passed")