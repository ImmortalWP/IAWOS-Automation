# core/web_automation.py — Playwright Browser Automation & Search Summarizer
# Handles:
#   - Named website mapping (GitHub, StackOverflow, Wikipedia, etc.)
#   - Direct URL validation & launching
#   - Google / YouTube search launching
#   - Headless Playwright search + BeautifulSoup extractive summarization
#     (falls back to httpx + BeautifulSoup if Playwright fails)

import json
import re
import webbrowser
from urllib.parse import quote_plus, urlparse

KNOWN_WEBSITES = {
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "chatgpt": "https://chatgpt.com",
    "github": "https://github.com",
    "stackoverflow": "https://stackoverflow.com",
    "wikipedia": "https://www.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "linkedin": "https://www.linkedin.com",
    "huggingface": "https://huggingface.co",
    "kaggle": "https://www.kaggle.com",
    "classroom": "https://classroom.google.com",
    "scholar": "https://scholar.google.com",
    "netflix": "https://www.netflix.com",
    "spotify": "https://open.spotify.com",
    "twitter": "https://x.com",
    "amazon": "https://www.amazon.com",
    "medium": "https://medium.com",
    "notion": "https://www.notion.so",
    "figma": "https://www.figma.com",
    "canva": "https://www.canva.com",
    "coursera": "https://www.coursera.org",
    "edx": "https://www.edx.org",
    "geeksforgeeks": "https://www.geeksforgeeks.org",
    "leetcode": "https://leetcode.com",
    "hackerrank": "https://www.hackerrank.com",
    "mdn": "https://developer.mozilla.org",
    "python docs": "https://docs.python.org/3/",
    "drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "whatsapp": "https://web.whatsapp.com",
    "discord": "https://discord.com/app",
    "bbc": "https://www.bbc.com/news",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "arxiv": "https://arxiv.org",
    "quora": "https://www.quora.com",
    "w3schools": "https://www.w3schools.com",
    "lms": "https://classroom.google.com",
}


def normalize_url(raw_url: str) -> str | None:
    """Validate and normalize a user-spoken URL (adds https:// when missing)."""
    if not raw_url:
        return None
    url = raw_url.strip().rstrip(".,;")
    if not url:
        return None
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        if url.startswith(("localhost", "127.0.0.1")):
            url = f"http://{url}"
        elif "." in url:
            url = f"https://{url}"
        else:
            return None
    parsed = urlparse(url)
    if not parsed.netloc:
        return None
    return url


def resolve_website_url(name: str) -> str | None:
    """Resolve a known website alias or domain-like string to a URL."""
    if not name:
        return None
    key = name.strip().lower()
    if key in KNOWN_WEBSITES:
        return KNOWN_WEBSITES[key]
    for alias, url in KNOWN_WEBSITES.items():
        if alias in key or key in alias:
            return url
    return normalize_url(key if "." in key else f"{key}.com")


class WebAutomation:
    """Browser launcher + Playwright-backed web search & result summarizer."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def open_url(self, url: str) -> tuple[bool, str]:
        normalized = normalize_url(url)
        if not normalized:
            return False, f"Invalid URL: '{url}'."
        try:
            webbrowser.open(normalized)
            return True, f"Opened {normalized}."
        except Exception as e:
            return False, f"Failed to open browser: {e}"

    def open_website(self, name: str) -> tuple[bool, str]:
        url = resolve_website_url(name)
        if not url:
            return False, "Please specify which website to open."
        return self.open_url(url)

    def search_google(self, query: str) -> tuple[bool, str]:
        if not query or not query.strip():
            return self.open_url(self.config.get("google_url", "https://www.google.com"))
        url = f"https://www.google.com/search?q={quote_plus(query.strip())}"
        ok, _ = self.open_url(url)
        return ok, f"Searching Google for '{query.strip()}'." if ok else "Failed to open Google search."

    def search_youtube(self, query: str) -> tuple[bool, str]:
        if not query or not query.strip():
            return self.open_url(self.config.get("youtube_url", "https://www.youtube.com"))
        url = f"https://www.youtube.com/results?search_query={quote_plus(query.strip())}"
        ok, _ = self.open_url(url)
        return ok, f"Searching YouTube for '{query.strip()}'." if ok else "Failed to open YouTube search."

    def ask_chatgpt(self, prompt: str) -> tuple[bool, str]:
        """Open ChatGPT with the spoken prompt already filled in."""
        prompt = (prompt or "").strip()
        base = self.config.get("chatgpt_url", "https://chatgpt.com").rstrip("/")
        if not prompt:
            return False, "Please say what you want to ask ChatGPT."
        ok, msg = self.open_url(f"{base}/?q={quote_plus(prompt)}")
        return ok, f"Asked ChatGPT: '{prompt}'." if ok else msg

    def summarize_youtube(self, query: str, max_results: int = 4) -> tuple[bool, str]:
        """Find YouTube videos on a topic, open the results, and summarize what was found."""
        q = (query or "").strip()
        if not q:
            return False, "Please specify a topic for the YouTube summary."
        url = f"https://www.youtube.com/results?search_query={quote_plus(q)}"
        videos = []
        for fetch in (self._fetch_with_playwright, self._fetch_with_httpx):
            html = fetch(url)
            videos = self._parse_youtube_results(html, max_results) if html else []
            if videos:
                break
        self.open_url(url)
        if not videos:
            return False, f"Could not read YouTube results for '{q}'. Opened the search in your browser instead."
        lines = [f"Top YouTube videos for '{q}':"]
        for i, v in enumerate(videos, start=1):
            facts = ", ".join(x for x in (v["channel"], v["length"], v["views"]) if x)
            line = f"{i}. {v['title']}" + (f" ({facts})" if facts else "")
            lines.append(line + (f": {v['snippet'][:160].rstrip()}" if v["snippet"] else ""))
        return True, "\n".join(lines)

    @staticmethod
    def _parse_youtube_results(html: str, max_results: int = 4) -> list[dict]:
        """Read the videoRenderer entries from YouTube's embedded ytInitialData JSON."""
        m = re.search(r"ytInitialData\s*=\s*", html or "")
        if not m:
            return []
        try:
            data, _ = json.JSONDecoder().raw_decode(html, m.end())
        except ValueError:
            return []

        def text_of(node) -> str:
            if not isinstance(node, dict):
                return ""
            return node.get("simpleText") or "".join(r.get("text", "") for r in node.get("runs", []))

        videos = []

        def walk(node):
            if len(videos) >= max_results:
                return
            if isinstance(node, dict):
                v = node.get("videoRenderer")
                if isinstance(v, dict) and v.get("videoId"):
                    snippets = v.get("detailedMetadataSnippets") or [{}]
                    videos.append({
                        "title": text_of(v.get("title")),
                        "channel": text_of(v.get("ownerText")),
                        "length": text_of(v.get("lengthText")),
                        "views": text_of(v.get("shortViewCountText")),
                        "snippet": text_of(snippets[0].get("snippetText")),
                        "url": f"https://www.youtube.com/watch?v={v['videoId']}",
                    })
                    return
                for child in node.values():
                    walk(child)
            elif isinstance(node, list):
                for child in node:
                    walk(child)

        walk(data)
        return videos

    def search_and_summarize(self, query: str, max_results: int = 4) -> tuple[bool, str]:
        """Perform a browser search with Playwright (fallback httpx) and summarize results."""
        if not query or not query.strip():
            return False, "Please specify a topic to search and summarize."

        q = query.strip()
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(q)}"
        html = self._fetch_with_playwright(search_url)
        engine_used = "Playwright"
        if not html:
            html = self._fetch_with_httpx(search_url)
            engine_used = "HTTP fallback"

        if not html:
            # Always still open search in browser so the user isn't left empty-handed
            self.search_google(q)
            return False, f"Could not fetch live results for '{q}'. Opened Google search in your browser instead."

        results = self._parse_ddg_results(html, max_results=max_results)
        if not results:
            self.search_google(q)
            return False, f"No parsable snippets found for '{q}'. Opened Google search in your browser instead."

        summary_lines = [f"Summary for '{q}' (via {engine_used}):"]
        for i, item in enumerate(results, start=1):
            snippet = item["snippet"][:180].rstrip()
            summary_lines.append(f"{i}. {item['title']}: {snippet}")
        return True, "\n".join(summary_lines)

    @staticmethod
    def _fetch_with_playwright(url: str, timeout_ms: int = 12000) -> str | None:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    context = browser.new_context(
                        user_agent=(
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                        )
                    )
                    page = context.new_page()
                    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                    return page.content()
                finally:
                    browser.close()
        except Exception as e:
            print(f"[Web] Playwright fetch unavailable ({e}). Trying HTTP fallback...")
            return None

    @staticmethod
    def _fetch_with_httpx(url: str, timeout_s: float = 8.0) -> str | None:
        try:
            import httpx
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            }
            resp = httpx.get(url, headers=headers, timeout=timeout_s, follow_redirects=True)
            if resp.status_code == 200:
                return resp.text
        except Exception as e:
            print(f"[Web] HTTP fetch failed ({e}).")
        return None

    @staticmethod
    def _parse_ddg_results(html: str, max_results: int = 4) -> list[dict]:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        results = []
        for res in soup.select(".result"):
            title_el = res.select_one(".result__title a, a.result__a")
            snippet_el = res.select_one(".result__snippet")
            if not title_el:
                continue
            title = " ".join(title_el.get_text(" ", strip=True).split())
            snippet = " ".join(snippet_el.get_text(" ", strip=True).split()) if snippet_el else ""
            if title and snippet:
                results.append({"title": title, "snippet": snippet, "url": title_el.get("href", "")})
            if len(results) >= max_results:
                break
        return results
