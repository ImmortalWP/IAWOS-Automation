# core/command_rules.py — Structured command grammar
# High-precision "verb + object" rules shared by the live classifier.
#
# Two groups:
#   match_guard()     runs BEFORE the models. It covers commands where a wrong guess does
#                     the opposite of what was asked (close vs. open, stop vs. start) and
#                     the commands that have no trained class (skip, recycle bin, ...).
#   match_structure() runs only when BERT is not confident. It recognises commands
#                     whose object (site, app, file, URL) already settles the intent.

import re

from core.nlp import AI_PROMPT_PATTERN, APPS, FILE_PATTERN, URL_PATTERN, WEBSITES

# Listed as "apps" for entity extraction, but they only exist as web pages
WEB_ONLY = {"lms", "classroom", "docs", "youtube", "chatgpt", "google", "gmail"}
DESKTOP_APPS = [a for a in APPS if a not in WEB_ONLY]

# Sites / apps with their own dedicated intent
_SITE_INTENT = {
    "google": "OPEN_GOOGLE",
    "youtube": "OPEN_YOUTUBE",
    "gmail": "OPEN_GMAIL",
    "chatgpt": "OPEN_CHATGPT",
}
_APP_INTENT = {
    "vscode": "OPEN_VSCODE",
    "calculator": "OPEN_CALCULATOR",
    "notepad": "OPEN_NOTEPAD",
}


def _alt(terms) -> str:
    # Longest first so "google drive" style names win over shorter ones
    return "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))


_APP = _alt(DESKTOP_APPS)
_SITE = _alt(WEBSITES)
_ART = r"(?:(?:the|my|a|an|this|that|current|running|installed|windows|google|microsoft|desktop)\s+)*"
_NOUN = r"(?:\s+(?:app|application|program|process|browser|window|software|editor))*"
_OPEN = (
    r"(?:open(?:\s+up)?|launch|start(?:\s+up)?|run|fire up|bring up|pull up|load|show(?:\s+me)?|"
    r"go to|take me to|navigate to|visit|browse(?:\s+to)?|head to|access|i need|use)"
)
_CLOSE = r"(?:force\s+)?(?:close|quit|exit|kill|terminate|end|stop|dismiss|shut(?:\s+down)?)"

_CLOSE_APP = re.compile(
    rf"^{_CLOSE}\s+(?:task\s+for\s+|(?:app|application|program|process|browser)\s+)?{_ART}"
    rf"(?:(?:app|application|program|process|browser)\s+)?(?P<app>{_APP})(?:\.exe)?{_NOUN}(?:\s+down)?$"
)

# "stop coding session" must end the session, never start a new one
_STOP_VERB = r"(?:stop|end|finish(?:\s+up)?|close(?:\s+out)?|quit|exit|terminate|wrap up|complete|done with|done)"
_OTHER_SESSION = r"(?:cod(?:e|ing)|programming|developer|development|assignment|homework|break|work(?:ing)?)"
_END_SESSION = re.compile(
    rf"\b{_STOP_VERB}\s+(?:(?:the|my|this|with|with my|with the|current)\s+)*{_OTHER_SESSION}"
    rf"(?:\s+(?:session|mode|workflow|timer|time|routine))?(?:\s+(?:now|for (?:now|today|tonight)))?$"
)
_PAUSE_OTHER = re.compile(
    rf"\bpause\s+(?:(?:the|my|this|current)\s+)*(?:{_OTHER_SESSION}(?:\s+(?:session|mode|workflow|timer))?|timer|session)$"
)
_RESUME_OTHER = re.compile(
    rf"\b(?:resume|continue|unpause)\s+(?:(?:the|my|this|current)\s+)*(?:{_OTHER_SESSION}(?:\s+(?:session|mode|workflow|timer))?|timer|session)$"
)
_BREAK = re.compile(r"\b(?:need|want|take|having|have)\s+a\s+(?:short\s+|quick\s+|little\s+)?(?:break|pause|breather|rest)\b")

_SKIP = re.compile(
    r"^(?:skip|jump|seek|fast forward|forward|rewind|go back|go forward)"
    r"(?:\s+(?:ahead|forward|back|backward|backwards|by|the video|video))*"
    r"(?:\s+\d+\s*(?:seconds?|secs?|s|minutes?|mins?|m))?(?:\s+(?:ahead|forward|back|backward|backwards))?$"
)
_SKIP_NEEDS = re.compile(r"\d|video|rewind|fast forward")
_BIN_EMPTY = re.compile(r"\b(?:empty|clear|clean(?: out)?)\s+(?:the\s+|my\s+)?(?:recycle bin|trash|bin)\b")
_BIN_OPEN = re.compile(rf"^{_OPEN}\s+(?:the\s+|my\s+)?(?:recycle bin|trash)\b")
_YT_SUMMARY = re.compile(r"\b(?:summari[sz]e|summary of|recap)\b.*\b(?:youtube|videos?)\b|\byoutube\b.*\b(?:summari[sz]e|summary)\b")

_URL_OPEN = re.compile(rf"^(?:{_OPEN}|open)\b")
_OPEN_SITE = re.compile(
    rf"^{_OPEN}\s+(?:the\s+|my\s+)?(?:google\s+(?=drive|docs|scholar|classroom))?(?P<site>{_SITE})"
    rf"(?P<web>(?:\s+(?:website|site|web|page|homepage|in browser|in the browser))*)$"
)
_HOME_URL = re.compile(r"(?<![\w/.])(google|youtube|chatgpt)\.com$")
_THE_SITE = re.compile(rf"^{_OPEN}\s+(?:the\s+)?(?:website|site)\s+(?P<site>{_SITE})$")
_OPEN_APP = re.compile(
    rf"^{_OPEN}\s+(?:(?:installed\s+)?(?:app|application|program)\s+)?{_ART}(?P<app>{_APP}){_NOUN}$"
)
_YT_EDU = re.compile(
    r"\b(?:educational|tutorials?|lectures?|lessons?|study|learn(?:ing)?|course|class|exams?|walkthrough|university|science)\b"
)
_YT_PLAIN_SEARCH = re.compile(r"^(?:search(?: on)? youtube for|youtube search)\b")
_YT_SEARCH_VERB = re.compile(r"\b(?:search|find|look (?:up|for)|play|watch)\b")
_SUMMARIZE_WEB = re.compile(
    r"\b(?:search|web|online|internet|google|browse|research|results?)\b.*\b(?:summar(?:y|i[sz]e)|gist|recap|condense|brief me)\b"
    r"|\b(?:summar(?:y|i[sz]ed?)|gist|recap)\b.*\b(?:search|web|online|internet|google|results?)\b"
)
_ACADEMIC_SEARCH = re.compile(
    r"\b(?:study|exam|lecture|academic|course|syllabus|tutorial)\s+topic\b|\bconcept of\b|"
    r"^(?:search(?: google)? for|search|look up|research|google)\s+topic\b|"
    r"\b(?:study (?:notes|material|explanation|guide)|academic explanation|lecture notes)\b"
)
_SEARCH_VERB = re.compile(r"^(?:search|look up|research|google|find|explain)\b")
_WEB_INFO = re.compile(
    r"\b(?:search|query|check|look)\b.*\b(?:the web|web|internet|online)\b|\b(?:internet|web) (?:search|lookup)\b|"
    r"\bfind\b.*\b(?:online|on the internet|on the web)\b"
)
_BARE_WEB_SEARCH = re.compile(r"^(?:search (?:the )?(?:web|internet|online)|(?:web|internet) search)$")
_READ = re.compile(r"^(?:help me\s+)?(?:read|summari[sz]e|extract text from)\b")
_DOC_OBJECT = re.compile(r"\b(?:pdf|document)\b")
_FILE_OBJECT = re.compile(r"\b(?:file|folder|directory|path)\b")
_KNOWN_FOLDER = re.compile(
    rf"^{_OPEN}\s+(?:the\s+|my\s+)*(?:(?:downloads|documents|desktop|pictures|videos|music|home)(?:\s+(?:folder|directory))?|computer|this pc|pc)$"
)
_ABS_PATH = re.compile(r"(?:[a-z]:[/\\]|~[/\\]|(?<!\S)/\w)")
_REMIND = re.compile(r"\b(?:remind|alert|notify|ping)\s+me\b|\b(?:set|create|add)\b.*\breminder\b")
_LOCK_WORD = re.compile(r"\b(?:lock\w*|secure)\b")
_TYPE = re.compile(r"^type\s+\S")


def match_guard(text: str) -> str | None:
    """Commands that must never be decided by a statistical guess."""
    if not text:
        return None
    if AI_PROMPT_PATTERN.search(text):
        return "ASK_CHATGPT"
    if _CLOSE_APP.match(text):
        return "CLOSE_APP"
    if _PAUSE_OTHER.search(text):
        return "PAUSE_SESSION"
    if _RESUME_OTHER.search(text):
        return "RESUME_SESSION"
    if _END_SESSION.search(text):
        return "END_SESSION"
    if _BREAK.search(text) and not _REMIND.search(text) and not text.startswith("tell me"):
        return "BREAK_WORKFLOW"
    if _SKIP.match(text) and _SKIP_NEEDS.search(text):
        return "SKIP_MEDIA"
    if _BIN_EMPTY.search(text):
        return "EMPTY_RECYCLE_BIN"
    if _BIN_OPEN.match(text):
        return "OPEN_RECYCLE_BIN"
    if _YT_SUMMARY.search(text):
        return "SUMMARIZE_YOUTUBE"
    return None


def match_exact_open(text: str) -> str | None:
    """Whole-sentence commands with a known object ("open my computer", "read notes.txt").

    Nothing is left to guess here, so these also run before BERT.
    """
    if not text or text == "show desktop":
        return None
    if _READ.match(text) and FILE_PATTERN.search(text) and "://" not in text:
        return "READ_DOCUMENT"
    if _KNOWN_FOLDER.match(text):
        return "OPEN_FILE_EXPLORER"
    m = _OPEN_APP.match(text)
    if m:
        return _APP_INTENT.get(m.group("app"), "OPEN_APP")
    m = _OPEN_SITE.match(text) or _THE_SITE.match(text)
    if m:
        return _SITE_INTENT.get(m.group("site"), "OPEN_WEBSITE")
    return None


def is_unsafe_guess(intent: str, text: str) -> bool:
    """Locking the PC needs a word that asks for it, whatever a model predicts."""
    return intent == "LOCK_COMPUTER" and not _LOCK_WORD.search(text)


def match_structure(text: str) -> str | None:
    """Commands whose object already identifies the intent."""
    if not text:
        return None
    if _TYPE.match(text):
        return "GUI_AUTOMATION"
    if _REMIND.search(text):
        return "SET_STUDY_REMINDER"

    file_match = FILE_PATTERN.search(text)
    if file_match and text.startswith(("create", "make", "new", "generate", "build", "write")):
        return "CREATE_TEXT_FILE"
    if _READ.match(text) and (file_match or _DOC_OBJECT.search(text)):
        return "READ_DOCUMENT"
    if _URL_OPEN.match(text):
        if _ABS_PATH.search(text) and "://" not in text:
            return "OPEN_FILE_OR_DIR"
        if file_match and "://" not in text and "www." not in text:
            if _DOC_OBJECT.search(text) or file_match.group(1).endswith(".pdf"):
                return "READ_DOCUMENT"
            return "OPEN_FILE_OR_DIR"
        if URL_PATTERN.search(text):
            m_home = _HOME_URL.search(text)
            return _SITE_INTENT[m_home.group(1)] if m_home else "OPEN_URL"
        if _KNOWN_FOLDER.match(text) and text != "show desktop":
            return "OPEN_FILE_EXPLORER"
        m = _OPEN_APP.match(text)
        if m:
            return _APP_INTENT.get(m.group("app"), "OPEN_APP")
        m = _OPEN_SITE.match(text) or _THE_SITE.match(text)
        if m:
            return _SITE_INTENT.get(m.group("site"), "OPEN_WEBSITE")

    if "youtube" in text:
        if _YT_PLAIN_SEARCH.match(text):
            return "SEARCH_YOUTUBE"
        if _YT_EDU.search(text):
            return "STUDENT_EDU_YOUTUBE"
        if _YT_SEARCH_VERB.search(text) and not text.endswith("watch youtube"):
            return "SEARCH_YOUTUBE"
    if _SUMMARIZE_WEB.search(text):
        return "SEARCH_AND_SUMMARIZE"
    if _SEARCH_VERB.match(text) and _ACADEMIC_SEARCH.search(text):
        return "STUDENT_SEARCH_TOPIC"
    if _WEB_INFO.search(text) and not _BARE_WEB_SEARCH.match(text) and not _FILE_OBJECT.search(text):
        return "WEB_SEARCH_INFO"
    return None
