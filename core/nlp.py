# core/nlp.py — NLP Text Normalizer + Entity Extractor + Sentence Encoder
# Pre-compiled regexes for speed; standalone normalize_text() and extract_entities()
# usable in training and tests without loading SentenceTransformer.

import re

# Only true hesitation sounds. Words like "like" or "know" can carry meaning.
FILLER_PATTERN = re.compile(r"\b(?:um+|uh+|erm?|hmm+|you know|basically|literally)\b")
PUNCT_KEEP_TECH = re.compile(r"[^\w\s+#.\-:/]")
TRAILING_DOT = re.compile(r"\.(?!\w)")
STUTTER_PATTERN = re.compile(r"\b(\w+)(?: \1\b)+")
MULTI_SPACE = re.compile(r"\s+")
# "like" is dropped only where it is a filler ("open like youtube"), never where it
# carries meaning ("i like pizza", "videos like this").
FILLER_LIKE = re.compile(
    r"^like\s+|(?<=\bopen )like\s+|(?<=\bstart )like\s+|(?<=\bclose )like\s+|(?<=\bsearch )like\s+|"
    r"(?<=\blaunch )like\s+|(?<=\bcreate )like\s+|(?<=\bto )like\s+|(?<=\bfor )like\s+(?=\d)"
)

_CONTRACTIONS_RAW = [
    (r"\bcan't\b", "cannot"), (r"\bwon't\b", "will not"), (r"n't\b", " not"),
    (r"\bwhat's\b", "what is"), (r"\blet's\b", "let us"), (r"\blets\b", "let us"),
    (r"\bim\b", "i am"), (r"\bthats\b", "that is"), (r"'m\b", " am"),
    (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"),
    (r"'d\b", " would"), (r"'s\b", ""),
]
CONTRACTIONS = [(re.compile(p), repl) for p, repl in _CONTRACTIONS_RAW]

# Spoken variants and real ASR mistakes observed in test logs (database/iawos.db).
_CORRECTIONS_RAW = [
    (r"\b(?:v s code|vs code|visual studio code)\b", "vscode"),
    (r"\b(?:ms word|microsoft word)\b", "word"),
    (r"\bl m s\b", "lms"),
    (r"\bnote ?shun\b", "notion"),
    (r"\bclass room\b", "classroom"),
    (r"\byou tube\b", "youtube"),
    (r"\bchat g ?p ?t\b", "chatgpt"),
    (r"\bscreen shot\b", "screenshot"),
    (r"\bscreen grab\b", "screengrab"),
    (r"\bend season\b", "end session"),
    (r"\bcoding system\b", "coding session"),
    (r"\bstudy system\b", "study session"),
    # Whisper mishearings of "study session" and the other session commands
    (r"\b(stop|start|end|pause|resume|begin|continue)\s+(the\s+|my\s+)?(?:steady|studdy|stud|sturdy|studied|studies|study)\s+"
     r"(?:sessions|season|seasons|section|sections|cession|station)\b", r"\1 \2study session"),
    (r"\b(stop|start|end|pause|resume|begin|continue)\s+(the\s+|my\s+)?(?:steady|studdy|stud|sturdy|studied|studies)\s+session\b",
     r"\1 \2study session"),
    (r"^(?:stopped|stops|top|stock|stopping|stuff)\s+(?:the\s+|my\s+)?study session\b", "stop study session"),
    (r"^(?:stop|top|the) story says (?:on|son)$", "stop study session"),   # heard on 2026-12-30
    (r"\b(stop|start|end|pause|resume)\s+(cod(?:e|ing)|assignment)\s+(?:sessions|season|section|cession)\b", r"\1 \2 session"),
    (r"\biassistant\b", "ai assistant"),
    (r"\bg mail\b", "gmail"),
    (r"\bnote pad\b", "notepad"),
    (r"\bcalc\b", "calculator"),
    (r"\bstack overflow\b", "stackoverflow"),
    (r"\bgit hub\b", "github"),
    (r"\bhugging face\b", "huggingface"),
    (r"\bfile manager\b", "file explorer"),
    (r"\bwindows explorer\b", "file explorer"),
    (r"\b(?:coading|codding|coeding)\b", "coding"),
    (r"\b(?:studing|studyng)\b", "studying"),
    (r"\basignment\b", "assignment"),
]
CORRECTIONS = [(re.compile(p), repl) for p, repl in _CORRECTIONS_RAW]

PREFIX_PATTERN = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so)\s+|iawos\s+|please\s+|kindly\s+|"
    r"(?:can|could|would|will) you\s+|"
    r"(?:i want|i need|i would like)(?: you)? to\s+)+"
)
SUFFIX_PATTERN = re.compile(r"(?:\s+(?:please|for me|thank you|thanks|right now))+$")

APPS = [
    "vscode", "notion", "word", "excel", "powerpoint", "calculator", "notepad",
    "chrome", "edge", "firefox", "terminal", "powershell", "cmd", "paint",
    "spotify", "discord", "vlc", "teams", "zoom", "taskmgr", "settings",
    "control", "obsidian", "sublime", "pycharm", "snippingtool", "lms", "classroom",
    "docs", "youtube", "chatgpt", "google", "gmail",
]
WEBSITES = [
    "github", "stackoverflow", "wikipedia", "reddit", "linkedin", "huggingface",
    "kaggle", "classroom", "scholar", "netflix", "spotify", "twitter", "amazon",
    "medium", "notion", "figma", "canva", "coursera", "edx", "geeksforgeeks",
    "leetcode", "hackerrank", "mdn", "python docs", "drive", "docs", "whatsapp",
    "discord", "bbc", "instagram", "facebook", "arxiv", "quora", "w3schools",
    "gmail", "youtube", "chatgpt", "google", "lms",
]
TASKS = ["assignment", "project", "lab report", "presentation", "exam", "notes", "homework", "essay", "thesis", "report"]

_APP_PATTERNS = [(term, re.compile(rf"\b{re.escape(term)}\b")) for term in APPS]
_SITE_PATTERNS = [(term, re.compile(rf"\b{re.escape(term)}\b")) for term in WEBSITES]
_TASK_PATTERNS = [(term, re.compile(rf"\b{re.escape(term)}\b")) for term in TASKS]

TIME_PATTERN = re.compile(
    r"\b(today|tonight|tomorrow|next week|this week|"
    r"sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b"
)
URL_PATTERN = re.compile(
    r"(https?://[^\s]+|www\.[^\s]+|localhost:\d{2,5}|127\.0\.0\.1:\d{2,5}|"
    r"\b[a-z0-9][a-z0-9\-]*\.(?:com|org|net|edu|gov|io|co|ai|dev|py|me)(?:/[^\s]*)?)",
    re.IGNORECASE,
)
FILE_PATTERN = re.compile(
    r"([a-zA-Z0-9_\-./\\:~]+\.(?:pdf|txt|docx?|xlsx?|pptx?|md|csv|json|py|png|jpe?g|bat|log))",
    re.IGNORECASE,
)
WIN_PATH_PATTERN = re.compile(r"([a-zA-Z]:[/\\][^\s\"']+)", re.IGNORECASE)
DURATION_PATTERN = re.compile(
    r"\b(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b"
)
VOLUME_LEVEL_PATTERN = re.compile(r"\b(?:to\s+)?(\d{1,3})\s*(?:percent|%)?\b")

SEARCH_PATTERNS = [
    re.compile(r"(?:search(?: the)? web and summarize(?: results for)?|search google and summarize|perform a browser search and summarize|search and summarize(?: results for)?|look up and (?:give me a )?summary of|summarize(?: top)?(?: google| search| web)?(?: results| hits)? for|browse and summarize(?: information about)?|fetch and summarize(?: web results for)?|research and summarize|search and brief me on|search and condense results for|search and recap(?: top answers for)?|search and read out summary of|find and summarize(?: top results for)?|find online and summarize|google and summarize)\s+(.+)$"),
    re.compile(r"(?:search(?: on)? youtube for|youtube search|find(?: a)?(?: educational)?(?: video| videos| playlist| lecture| walkthrough| tutorial| lesson| clip)?s? on youtube (?:about|for|on)|look up .+ on youtube)\s+(.+)$"),
    re.compile(r"(?:search(?: on)? google for(?: study topic| exam topic| topic)?|google search(?: for)?|search the web for|search online for|search internet for|web search(?: for)?|look up(?: topic| lecture topic| exam topic| study notes on| online)?(?: for| about)?|find(?: study material| academic explanation| online details| info online| information on the web| notes)?(?: on google| online| about| on)?|research(?: academic)?(?: topic)?|search(?: academic| study)? topic|google(?: topic| study guide for| tutorial topic)?)\s+(.+)$"),
]
FOLDER_NAME_PATTERN = re.compile(
    r"(?:create|make|new|build|set up|generate|add)(?:\s+a)?(?:\s+new|\s+empty|\s+project)?\s+(?:folder|directory)(?:\s+called|\s+named|\s+titled|\s+for my|\s+for)?\s+(.+)$"
)
NOTE_TEXT_PATTERN = re.compile(
    r"(?:study note|lecture note|revision note|class note|study memo|notes?)\s*(?:about|on|titled|saying|for|remembering|summarizing|covering)?\s+(.+)$"
)
REMINDER_TEXT_PATTERN = re.compile(
    r"(?:remind me(?:\s+in\s+\d+\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))?\s+to|reminder(?:\s+for\s+\d+\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))?\s+(?:to|for)|alert me(?:\s+in\s+\d+\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))?\s+to|notify me(?:\s+after\s+\d+\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))?\s+to)\s+(.+)$"
)
TYPE_TEXT_PATTERN = re.compile(r"\btype\s+(.+)$")
# "ask chatgpt to explain recursion", "tell chatgpt: write an outline"
AI_PROMPT_PATTERN = re.compile(
    r"\b(?:ask|tell|prompt|get|have)\s+(?:chat\s?gpt|the ai|ai assistant)\s*:?\s+(?:to\s+|about\s+|for\s+)?(?!ready\b)(.+)$",
    re.IGNORECASE,
)
# Last-resort query extraction, tried only after SEARCH_PATTERNS
FALLBACK_QUERY_PATTERNS = [
    re.compile(r"\b(?:summary|gist|recap|overview|results|facts|info|information|details|findings) (?:of|for|on|about) (.+)$"),
    re.compile(r"\b(?:search(?:es|ing)?|look(?:up| up)?|query|check|find)\b.*?\b(?:for|about|on|regarding) (.+)$"),
    re.compile(r"\b(?:summari[sz]e|recap|condense) (.+)$"),
    re.compile(r"\b(?:web search|web lookup|internet search|search topic|research|explain|find out who|find out) (.+)$"),
]
YOUTUBE_QUERY_PATTERNS = [
    re.compile(r"\byoutube\b.*?\b(?:about|for|on|of|to learn|to study|learn|study) (.+)$"),
    re.compile(r"\b(?:videos?|tutorials?|lectures?|lessons?|clips?|course)\b.*?\b(?:about|for|on|of) (?!youtube\b)(.+)$"),
    re.compile(r"^(?:search(?: for)?|find(?: a| an| me)?|look (?:up|for)|play|watch|show(?: me)?|learn|summari[sz]e) (.+?)\s+(?:on|from|in) youtube\b"),
    re.compile(r"^youtube search (?:for )?(.+)$"),
]
SKIP_BACK_PATTERN = re.compile(r"\b(?:back|backwards?|rewind)\b")

_GENERIC_WORDS = {
    "on desktop", "desktop", "for me", "please", "now", "here", "new", "a", "the",
    "something", "information", "online", "web", "in my study folder", "folder", "directory",
}

_HOTKEY_MAP = [
    (re.compile(r"\b(?:copy|ctrl\s*c)\b"), ["ctrl", "c"]),
    (re.compile(r"\b(?:paste|ctrl\s*v)\b"), ["ctrl", "v"]),
    (re.compile(r"\b(?:cut|ctrl\s*x)\b"), ["ctrl", "x"]),
    (re.compile(r"\b(?:select all|ctrl\s*a)\b"), ["ctrl", "a"]),
    (re.compile(r"\b(?:undo|ctrl\s*z)\b"), ["ctrl", "z"]),
    (re.compile(r"\b(?:redo|ctrl\s*y)\b"), ["ctrl", "y"]),
    (re.compile(r"\b(?:save|ctrl\s*s)\b"), ["ctrl", "s"]),
    (re.compile(r"\b(?:switch window|alt\s*tab)\b"), ["alt", "tab"]),
    (re.compile(r"\b(?:minimize window)\b"), ["win", "down"]),
    (re.compile(r"\b(?:maximize window)\b"), ["win", "up"]),
    (re.compile(r"\b(?:show desktop)\b"), ["win", "d"]),
    (re.compile(r"\b(?:close current window|alt\s*f4)\b"), ["alt", "f4"]),
    (re.compile(r"\b(?:open new tab|ctrl\s*t)\b"), ["ctrl", "t"]),
    (re.compile(r"\b(?:close tab|ctrl\s*w)\b"), ["ctrl", "w"]),
]
_SINGLE_KEY_MAP = [
    (re.compile(r"\benter\b"), "enter"),
    (re.compile(r"\b(?:escape|esc)\b"), "esc"),
    (re.compile(r"\btab\b"), "tab"),
    (re.compile(r"\bspace\b"), "space"),
    (re.compile(r"\bbackspace\b"), "backspace"),
    (re.compile(r"\b(?:refresh|f5)\b"), "f5"),
    (re.compile(r"\bpage down\b"), "pagedown"),
    (re.compile(r"\bpage up\b"), "pageup"),
]


def normalize_text(text: str) -> str:
    """Fast, pure-Python text normalizer shared by training and live inference."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.lower().replace("\u2019", "'").strip()
    if not cleaned:
        return ""
    for pattern, repl in CONTRACTIONS:
        cleaned = pattern.sub(repl, cleaned)
    # Keep + # . - : / so c++, c#, main.py, C:/path, and https://urls survive
    cleaned = PUNCT_KEEP_TECH.sub(" ", cleaned)
    cleaned = TRAILING_DOT.sub(" ", cleaned)
    cleaned = FILLER_PATTERN.sub(" ", cleaned)
    cleaned = MULTI_SPACE.sub(" ", cleaned).strip()
    cleaned = FILLER_LIKE.sub("", cleaned)
    for pattern, repl in CORRECTIONS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = STUTTER_PATTERN.sub(r"\1", cleaned)
    stripped = SUFFIX_PATTERN.sub("", PREFIX_PATTERN.sub("", cleaned))
    return stripped.strip() or cleaned


def extract_entities(normalized: str, raw_text: str | None = None) -> dict:
    """Extract structured slots for Student, Web, and Desktop workflows."""
    source_raw = (raw_text or normalized or "").strip()
    entities = {
        "apps": [],
        "app": None,
        "website": None,
        "tasks": [],
        "time": [],
        "query": None,
        "url": None,
        "folder_name": None,
        "file_name": None,
        "target_path": None,
        "note_text": None,
        "reminder_text": None,
        "duration_seconds": None,
        "volume_action": None,
        "volume_level": None,
        "gui_action": None,
        "key": None,
        "keys": None,
        "type_text": None,
        "ai_prompt": None,
        "skip_back": False,
    }
    if not normalized:
        return entities

    entities["apps"] = [term for term, pat in _APP_PATTERNS if pat.search(normalized)]
    if entities["apps"]:
        entities["app"] = entities["apps"][0]

    for site, pat in _SITE_PATTERNS:
        if pat.search(normalized):
            entities["website"] = site
            break

    entities["tasks"] = [term for term, pat in _TASK_PATTERNS if pat.search(normalized)]
    entities["time"] = TIME_PATTERN.findall(normalized)

    # URL extraction (preserve original case/path from source_raw)
    m_url = URL_PATTERN.search(source_raw)
    if m_url:
        entities["url"] = m_url.group(1).rstrip(".,;")

    # Windows path or filename
    m_win = WIN_PATH_PATTERN.search(source_raw)
    if m_win:
        entities["target_path"] = m_win.group(1).rstrip(".,;")
    m_file = FILE_PATTERN.search(source_raw)
    if m_file:
        entities["file_name"] = m_file.group(1).rstrip(".,;")
        if not entities["target_path"]:
            entities["target_path"] = entities["file_name"]

    # Common named directories for File Explorer / Study folder
    for folder_key in ("downloads", "documents", "desktop", "pictures", "videos", "music", "home"):
        if re.search(rf"\b{folder_key}\b", normalized) and not entities["target_path"]:
            entities["target_path"] = folder_key
            break

    # Duration parsing (seconds / minutes / hours)
    m_dur = DURATION_PATTERN.search(normalized)
    if m_dur:
        qty = int(m_dur.group(1))
        unit = m_dur.group(2)
        if unit.startswith("h"):
            entities["duration_seconds"] = qty * 3600
        elif unit.startswith("m"):
            entities["duration_seconds"] = qty * 60
        else:
            entities["duration_seconds"] = qty

    # Search query extraction
    for pat in SEARCH_PATTERNS:
        m = pat.search(normalized)
        if m:
            cand = m.group(1).strip()
            cand = re.sub(r"\s+on\s+(?:google|youtube)$", "", cand).strip()
            if cand and cand not in _GENERIC_WORDS:
                entities["query"] = cand
                break
    # Special case: "find youtube video on/about X" or "watch youtube tutorial on X"
    if not entities["query"] and "youtube" in normalized:
        m_yt = re.search(r"(?:youtube|video|videos|tutorial|tutorials|lecture|lesson)s?\s+(?:about|for|on)\s+(.+)$", normalized)
        if m_yt:
            cand = m_yt.group(1).strip()
            if cand and cand not in _GENERIC_WORDS:
                entities["query"] = cand

    # YouTube phrases carry the topic in several word orders
    if "youtube" in normalized or re.search(r"\bvideos?\b", normalized):
        if not entities["query"] or "youtube" in entities["query"]:
            entities["query"] = None
            for pat in YOUTUBE_QUERY_PATTERNS:
                m = pat.search(normalized)
                if m:
                    cand = re.sub(r"\s+(?:on|from) youtube$", "", m.group(1).strip())
                    if cand and cand not in _GENERIC_WORDS and cand not in ("educational videos", "exams", "youtube"):
                        entities["query"] = cand
                        break
        # "videos" here means YouTube videos, not the Videos folder
        if "youtube" in normalized and entities["target_path"] == "videos":
            entities["target_path"] = None
    if not entities["query"] and "youtube" not in normalized:
        for pat in FALLBACK_QUERY_PATTERNS:
            m = pat.search(normalized)
            if m:
                cand = m.group(1).strip()
                if cand and cand not in _GENERIC_WORDS:
                    entities["query"] = cand
                    break

    # Prompt for ChatGPT keeps the original capitalisation and punctuation
    m_ai = AI_PROMPT_PATTERN.search(source_raw) or AI_PROMPT_PATTERN.search(normalized)
    if m_ai:
        entities["ai_prompt"] = m_ai.group(1).strip()

    # Skip direction for video playback
    entities["skip_back"] = bool(SKIP_BACK_PATTERN.search(normalized))

    # Folder name extraction
    m_folder = FOLDER_NAME_PATTERN.search(normalized)
    if m_folder:
        cand = re.sub(r"\s+on desktop$", "", m_folder.group(1).strip()).strip()
        if cand and cand not in _GENERIC_WORDS:
            entities["folder_name"] = cand

    # Study note content
    m_note = NOTE_TEXT_PATTERN.search(normalized)
    if m_note:
        cand = m_note.group(1).strip()
        if cand and cand not in _GENERIC_WORDS:
            entities["note_text"] = cand

    # Reminder text
    m_rem = REMINDER_TEXT_PATTERN.search(normalized)
    if m_rem:
        cand = m_rem.group(1).strip()
        cand = re.sub(r"\s+in\s+\d+\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)$", "", cand).strip()
        if cand:
            entities["reminder_text"] = cand

    # Volume controls
    if any(w in normalized for w in ("unmute", "sound back on", "restore sound")):
        entities["volume_action"] = "unmute"
    elif any(w in normalized for w in ("mute", "silence audio", "shut off audio")):
        entities["volume_action"] = "mute"
    elif re.search(r"\b(?:set|change)\s+(?:the\s+)?(?:volume|sound|audio)\b", normalized):
        entities["volume_action"] = "set"
        if "max" in normalized:
            entities["volume_level"] = 100
        else:
            m_lvl = VOLUME_LEVEL_PATTERN.search(normalized)
            if m_lvl:
                entities["volume_level"] = max(0, min(100, int(m_lvl.group(1))))
    elif any(w in normalized for w in ("increase", "turn up", "volume up", "raise", "louder", "boost", "higher", "sound up", "audio up")):
        entities["volume_action"] = "up"
    elif any(w in normalized for w in ("decrease", "turn down", "volume down", "lower", "quieter", "drop", "sound down", "audio down", "quiet down")):
        entities["volume_action"] = "down"

    # GUI keyboard & mouse automation
    if "scroll down" in normalized:
        entities["gui_action"] = "scroll_down"
    elif "scroll up" in normalized:
        entities["gui_action"] = "scroll_up"
    elif "double click" in normalized:
        entities["gui_action"] = "double_click"
    elif "right click" in normalized:
        entities["gui_action"] = "right_click"
    elif re.search(r"\bclick\b", normalized):
        entities["gui_action"] = "click"
    elif TYPE_TEXT_PATTERN.search(normalized):
        entities["gui_action"] = "type_text"
        entities["type_text"] = TYPE_TEXT_PATTERN.search(normalized).group(1).strip()
    else:
        for pat, keys in _HOTKEY_MAP:
            if pat.search(normalized):
                entities["gui_action"] = "hotkey"
                entities["keys"] = keys
                break
        if not entities["gui_action"]:
            for pat, key in _SINGLE_KEY_MAP:
                if pat.search(normalized):
                    entities["gui_action"] = "press_key"
                    entities["key"] = key
                    break

    return entities


class NLPProcessor:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.encoder = None
        self._load_encoder()

    def _load_encoder(self):
        print(f"[NLP] Loading sentence encoder: {self.model_name} ...")
        try:
            from sentence_transformers import SentenceTransformer
            try:
                self.encoder = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self.encoder = SentenceTransformer(self.model_name)
            print("[NLP] Encoder loaded.")
        except Exception as e:
            print(f"[NLP] Encoder unavailable ({e}). Falling back to normalization-only.")
            self.encoder = None

    @property
    def has_encoder(self) -> bool:
        return self.encoder is not None

    def normalize(self, text: str) -> str:
        return normalize_text(text)

    def extract_entities(self, normalized: str, raw_text: str | None = None) -> dict:
        return extract_entities(normalized, raw_text=raw_text)

    def get_embedding(self, text):
        if self.encoder is None:
            return None
        if isinstance(text, str) and not text:
            return None
        return self.encoder.encode(text, convert_to_numpy=True, normalize_embeddings=True)

    def process(self, raw_text: str):
        normalized = self.normalize(raw_text)
        embedding = self.get_embedding(normalized)
        return normalized, embedding

    def process_batch(self, texts):
        normalized = [self.normalize(t) for t in texts]
        embeddings = self.get_embedding(normalized)
        return normalized, embeddings
