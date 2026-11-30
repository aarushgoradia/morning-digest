#!/usr/bin/env python3
"""Morning digest: fetch feeds, rank with an LLM against taste.md, render public/index.html.

Two editions a day, shown as two tabs. STEM: five fresh picks. Literary: about seven pieces of
any age, drawn from new issues and from magazine archives, chosen for the writing.

Usage:
    python digest.py            # normal run (uses ANTHROPIC_API_KEY if set, writes state/)
    python digest.py --no-llm   # force the chronological fallback
    python digest.py --mock     # offline: synthetic feeds + fake LLM response, no state writes
    python digest.py --dry-run  # real feeds, but don't write state/ or touch GitHub issues
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import logging
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import feedparser
import yaml
from dateutil import parser as dateparser
from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
SEEN_PATH = STATE / "seen.json"
PAGES_PATH = STATE / "pages.json"
FEEDBACK_PATH = STATE / "feedback.jsonl"
LEARNED_PATH = STATE / "learned_taste.md"
META_PATH = STATE / "meta.json"
LIBRARY_PATH = STATE / "library.json"  # {url: {title, source, category, why_it_matters, list, added}}
LIBRARY_LISTS = ("later", "saved")
ARCHIVE_DIR = STATE / "archive"  # one small JSON file per day: that day's picks

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
LOOKBACK_HOURS = int(os.environ.get("LOOKBACK_HOURS", "48"))
EXPANDED_LOOKBACK_HOURS = 24 * 7  # used when the normal window is thin
MIN_CANDIDATES = 15
MAX_CANDIDATES = 500
MAX_PER_SOURCE = 5  # newest N per source, so busy feeds can't crowd out quiet ones
TOP_N = 5  # STEM picks per day
LITERARY_N = 7  # Literary picks per day (fewer if the day doesn't earn seven)
LITERARY_SHORTLIST_N = 24  # 12 recent + 12 from the archives, shortlisted in separate passes
LITERARY_MIN_OLD = 2  # at least this many of the day's Literary picks come from the archives
LITERARY_WINDOW_DAYS = 45  # "new" on the Literary tab; anything older counts as archive
LITERARY_MAX_NEW = 320  # candidates shown to the first-pass editor
LITERARY_MAX_OLD = 280
ARCHIVE_YEARS = 3  # a pick this old or older is shelved under "From the Archives"
SHELF_DAYS = 21  # earlier Literary picks stay on the page this long, until rated or saved
SHELF_MAX = 6
SHORTLIST_N = 14  # first pass keeps this many; their full text is read before the final pick
FULL_TEXT_WORDS = 1500  # how much of each shortlisted article the final pass reads
WORDS_PER_MINUTE = 238
USER_AGENT = "Mozilla/5.0 (compatible; morning-digest/1.0; +https://github.com)"  # GitHub API only
# Some sites (Substack especially) refuse obvious bots from cloud IPs, so feeds and
# articles are fetched with the headers a desktop Chrome would send.
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, text/html;q=0.8, */*;q=0.7",
    "Accept-Language": "en-US,en;q=0.9",
}
FEEDBACK_ISSUE_PREFIX = "Digest feedback"
SEEN_RETENTION_DAYS = 30

log = logging.getLogger("digest")


# --------------------------------------------------------------------------- utils

def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text or "")
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def word_count(text: str) -> int:
    return len(text.split()) if text else 0


def http_get(url: str, timeout: int = 15, headers: dict | None = None) -> bytes:
    # Try browser-like headers first; some sites block those instead, so on a 403
    # retry once as a plain, honest bot.
    # A 429 (rate limit) gets two more tries after a pause.
    attempts = [BROWSER_HEADERS, {"User-Agent": USER_AGENT}]
    url = urllib.parse.quote(url, safe=":/?&=%#+,;@~!$'()*[]")  # accented letters in a path
    waits = [5, 15]
    i = 0
    while True:
        req = urllib.request.Request(url, headers={**attempts[i], **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and waits:
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                time.sleep(min(int(retry_after), 30) if retry_after.isdigit() else waits[0])
                waits.pop(0)
            elif exc.code == 403 and i < len(attempts) - 1:
                i += 1
            else:
                raise


def check_feeds(feeds: list[dict]) -> int:
    """Fetch every source once and report which ones work from this machine."""
    def probe(feed):
        try:
            if feed.get("type") == "archive":
                return feed, len(fetch_archive_source(feed)), ""
            return feed, len(fetch_page_source(feed) if feed.get("type") == "page"
                             else parse_feed(feed, http_get(feed["url"]))), ""
        except Exception as exc:
            return feed, 0, str(exc)[:80]

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(probe, feeds))
    bad = [(f, err or "no dated entries") for f, n, err in results if not n]
    for f, why in bad:
        print(f"FAIL  {f['name']:<45} {why}")
    print(f"\n{len(feeds) - len(bad)}/{len(feeds)} sources OK")
    return 0


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def read_feedback() -> list[dict]:
    if not FEEDBACK_PATH.exists():
        return []
    out = []
    for line in FEEDBACK_PATH.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping bad feedback line: %s", line[:80])
    return latest_vote_per_article(out)


def latest_vote_per_article(feedback: list[dict]) -> list[dict]:
    """If an article was rated more than once (e.g. feedback sent twice), keep only the latest."""
    latest = {f["url"]: f for f in feedback}
    return [f for f in feedback if latest[f["url"]] is f]


# --------------------------------------------------------------------------- sections

# The digest is two separate editions, one per tab. A source belongs to one of them, by its
# category (or an explicit `section:` in feeds.yaml), and each edition is ranked on its own.
STEM_CATEGORIES = {"hardware", "systems", "ai-ml", "robotics", "math-physics", "explainers", "science-essays"}

SECTIONS = {
    "stem": {
        "label": "STEM",
        "n": TOP_N,
        "shortlist_n": SHORTLIST_N,
        "scope": "This is the STEM edition: science, engineering, mathematics and technology. A separate "
                 "edition covers literature and the humanities, so leave essays, criticism, history and fiction to it.",
        "fields": "AI/ML, chips & computer architecture, systems, robotics & RL, math, physics",
        "mix": "Each of the {core} interest picks should come from a DIFFERENT field where the day allows "
               "({fields}), and never more than 2 from one field.",
        "wildcard": "the single best science or engineering piece from OUTSIDE those fields (biology, "
                    "medicine, chemistry, energy, materials, earth and space, how something is built)",
        "shortlist": "the best 2-3 from each of: AI/ML; chips, computer architecture & systems; robotics & RL; "
                     "math & physics. Add 3 wildcard contenders from other sciences and engineering.",
        "wild_note": "Outside your usual fields: the best science or engineering piece today that you "
                     "probably wouldn't have gone looking for.",
    },
    "literary": {
        "label": "Literary",
        "n": LITERARY_N,
        "shortlist_n": LITERARY_SHORTLIST_N,
        "wild_note": "Something unexpected.",
    },
}

# Where a Literary pick sits on the page, in order.
SHELVES = [("featured", "Editor's pick"), ("essays", "Essays & Ideas"), ("criticism", "Criticism"),
           ("fiction", "Fiction & Poetry"), ("archives", "From the Archives"), ("wildcard", "Something Unexpected")]
FORMS = {"essay": "Essay", "criticism": "Criticism", "review": "Review-essay", "fiction": "Fiction",
         "poetry": "Poetry", "interview": "Interview", "reportage": "Reportage", "memoir": "Memoir",
         "history": "History", "philosophy": "Philosophy", "other": "Miscellany"}
FORM_SHELF = {"criticism": "criticism", "review": "criticism", "interview": "criticism",
              "fiction": "fiction", "poetry": "fiction"}
# How a reader gets at a source. Set per source in feeds.yaml; unknown sources show nothing.
ACCESS = {"free": "Free", "limited": "Some free articles", "library": "Princeton library", "paid": "Subscription"}


def feed_section(feed: dict) -> str:
    section = feed.get("section")
    return section if section in SECTIONS else "stem" if feed.get("category") in STEM_CATEGORIES else "literary"


def pick_section(p: dict) -> str:
    """Section of a pick. Archive entries from before the split have none, so go by category."""
    return p["section"] if p.get("section") in SECTIONS else feed_section(p)


# --------------------------------------------------------------------------- feeds

def load_feeds(path: Path = ROOT / "feeds.yaml") -> list[dict]:
    data = yaml.safe_load(path.read_text()) or {}
    feeds = data.get("feeds", data if isinstance(data, list) else [])
    return [{**f, "section": feed_section(f)} for f in feeds if f.get("name") and f.get("url")]


def entry_datetime(entry) -> dt.datetime | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        t = entry.get(key)
        if t:
            return dt.datetime(*t[:6], tzinfo=dt.timezone.utc)
    for key in ("published", "updated", "created"):
        if entry.get(key):
            try:
                d = dateparser.parse(entry[key])
                return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)
            except (ValueError, OverflowError):
                pass
    return None


def parse_feed(feed: dict, raw: bytes) -> list[dict]:
    parsed = feedparser.parse(raw)
    items = []
    for e in parsed.entries:
        link = e.get("link")
        published = entry_datetime(e)
        if not link or not published:
            continue
        summary = strip_html(e.get("summary", ""))
        full = ""
        if e.get("content"):
            full = strip_html(" ".join(c.get("value", "") for c in e.content))
        item = {
            "title": strip_html(e.get("title", "")) or "(untitled)",
            "url": link,
            "source": feed.get("source") or feed["name"],
            "category": feed.get("category", ""),
            "access": feed.get("access", ""),
            **({"follow": True} if feed.get("follow") else {}),
            "author": clean_author(strip_html(e.get("author", "")), feed.get("source") or feed["name"]),
            "published": published.isoformat(),
            "summary": summary or full[:1000],
            # Full-text word count when the feed ships content:encoded (0 = unknown).
            "words": word_count(full) if word_count(full) > word_count(summary) else 0,
        }
        split_byline(item)
        items.append(item)
    return items


def meta_tag(page: str, *names: str) -> str:
    for n in names:
        n = re.escape(n)
        m = (re.search(rf'<meta[^>]+(?:property|name|itemprop)=["\']{n}["\'][^>]*content=["\']([^"\']*)', page, re.I)
             or re.search(rf'<meta[^>]+content=["\']([^"\']*)["\'][^>]*(?:property|name|itemprop)=["\']{n}["\']', page, re.I))
        if m:
            return html.unescape(m.group(1)).strip()
    return ""


def scrape_post(url: str) -> dict:
    page = http_get(url).decode("utf-8", "ignore")
    title = meta_tag(page, "og:title", "twitter:title")
    if not title:
        m = re.search(r"(?is)<title>(.*?)</title>", page)
        title = strip_html(m.group(1)) if m else url
    published = meta_tag(page, "article:published_time", "datePublished", "date", "pubdate")
    m = re.search(r"(?is)<article.*?</article>", page)
    return {
        "title": title,
        "site": meta_tag(page, "og:site_name", "application-name"),
        "summary": meta_tag(page, "og:description", "description", "twitter:description"),
        "author": meta_tag(page, "author", "article:author"),
        "published": published,
        "words": word_count(strip_html(m.group(0) if m else page)),
    }


# Blog index pages watched for sources without a usable feed: {index_url: {post_url: meta}}.
PAGE_CACHE: dict[str, dict] = {}
EPOCH = dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc)


# Hosts a curator's page links to that are never the piece itself.
NOT_ARTICLES = re.compile(r"(?:^|\.)(?:twitter|x|facebook|instagram|youtube|linkedin|tumblr|threads|bsky|mastodon|"
                          r"google|apple|amazon|bookshop|spotify|substack|wordpress|automattic|newspack|ghost|"
                          r"wikipedia|wikimedia|archive|t|bit|mailchi|patreon|paypal)\.[a-z.]+$|^mastodon\.|^amzn\.")


def page_links(base: str, page: str, pattern: str, external: bool = False) -> list[tuple[str, str]]:
    """(url, link text) for the links on a page that look like articles: on the same site and
    matching `pattern`, or, for a curator (external), on any other site."""
    rx = re.compile(pattern or ".")
    host = urllib.parse.urlparse(base).netloc
    out: dict[str, str] = {}
    for m in re.finditer(r'''(?is)<a\b[^>]*?href=["\']([^"\'#]+)["\'][^>]*>(.*?)</a>''', page):
        url = urllib.parse.urljoin(base, html.unescape(m.group(1)).strip())
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or url.rstrip("/") == base.rstrip("/"):
            continue
        if external:
            if parsed.netloc == host or NOT_ARTICLES.search(parsed.netloc) or len(parsed.path) < 12:
                continue
        elif parsed.netloc != host or not rx.search(parsed.path):
            continue
        text = strip_html(m.group(2))
        if url not in out or len(text) > len(out[url]):
            out[url] = text
    return list(out.items())


def clean_title(title: str, source: str = "") -> str:
    """Drop the site name that pages tack onto their titles ("... | Aeon Essays")."""
    for sep in (" | ", " – ", " — ", " - ", " · "):
        head, _, tail = title.rpartition(sep)
        if head and (len(tail) <= 30 and (sep == " | " or tail.lower().removeprefix("the ") in source.lower())):
            return head.strip()
    return title.strip()


def clean_author(author: str, source: str = "") -> str:
    """Feeds often put the site, "Editor" or a no-reply address where the writer should be."""
    author = re.sub(r"\s*\(?\S+@\S+\)?", "", author or "").strip(" ,")
    if author.startswith("@"):  # a social handle, not a name
        return ""
    if author.startswith("http") or author.lower() in ("editor", "editors", "admin", "staff", "the editors", "unknown"):
        return ""
    plain = lambda t: re.sub(r"[^a-z]", "", t.lower().removeprefix("the "))
    return "" if plain(author) and (plain(author) in plain(source) or plain(source) in plain(author)) else author


# Magazines that fold the writer's name into the title, each in its own way. Where they do,
# the feed's "author" is usually whoever posted it, so the name in the title wins.
BYLINE_IN_TITLE = {
    "London Review of Books": re.compile(r"^(?P<author>[^·]{3,60}) · (?P<title>.+)$"),
    "Harper's Magazine": re.compile(r"^(?P<title>.+?),? by (?P<author>[^,]{3,60})$"),
    "The Paris Review": re.compile(r"^(?P<title>.+?) by (?P<author>[A-Z][^,]{2,60}?)(?:, translated by .+)?$"),
    "The London Magazine": re.compile(r"^(?P<title>.+?) by (?P<author>[A-Z][^,|]{2,60})$"),
    "Los Angeles Review": re.compile(r"^(?P<title>.+?) by (?P<author>[A-Z][^,|]{2,60})$"),
    "Minor Literatures": re.compile(r"^(?P<title>.+?) — (?P<author>[^\[—]{3,60}?)(?: \[.*\])?$"),
}
# Anywhere: “Title” by Author. The quotation marks make it safe to split.
QUOTED_BYLINE = re.compile(r"^[“\"‘](?P<title>.+?)[”\"’],? by (?P<author>[^,|]{3,60})$")
SECTION_PREFIX = re.compile(r"^(?:Fiction|Poetry|Poem|Essay|Essays|Review|Interview|Nonfiction|Archive) \| ", re.I)


def split_byline(c: dict) -> None:
    c["title"] = SECTION_PREFIX.sub("", c["title"])
    m = BYLINE_IN_TITLE.get(c["source"], re.compile("$^")).match(c["title"]) or QUOTED_BYLINE.match(c["title"])
    if m:
        c["title"] = m["title"].strip()
        c["author"] = m["author"].strip()


def site_name(url: str) -> str:
    return urllib.parse.urlparse(url).netloc.removeprefix("www.")


def year_iso(year: int) -> str:
    return f"{year:04d}-01-01T00:00:00+00:00"


def fill_template(feed: dict, rng: random.Random) -> str:
    """One random page of an archive: {a}/{b} from `ranges`, or {yyyy}/{mm}/{dd} from `dates`."""
    vals = {k: rng.randint(int(lo), int(hi)) for k, (lo, hi) in (feed.get("ranges") or {}).items()}
    if feed.get("dates"):
        d = feed["dates"]
        start, end = dt.date(int(d.get("from", 1950)), 1, 1), today_et().date() - dt.timedelta(days=200)
        day = start + dt.timedelta(days=rng.randrange((end - start).days))
        if "weekday" in d:
            day -= dt.timedelta(days=(day.weekday() - int(d["weekday"])) % 7)
        vals.update(yyyy=f"{day.year}", mm=f"{day.month:02d}", dd=f"{day.day:02d}")
    return feed["url"].format(**vals)


def fetch_archive_source(feed: dict, rng: random.Random | None = None) -> list[dict]:
    """A magazine's back catalogue: open a few random back issues (or random pages of a paged
    feed) each day and offer what's in them. Different pages every day, so over time the whole
    archive passes in front of the editor."""
    rng = rng or random.Random(f"{today_et():%Y-%m-%d}:{feed['name']}")
    source = feed.get("source") or feed["name"]
    year_rx = re.compile(feed.get("year_regex") or r"/((?:18|19|20)\d\d)/")
    items = []
    for _ in range(int(feed.get("sample", 2))):
        url = fill_template(feed, rng)
        try:
            raw = http_get(url)
            if feed.get("via_pattern"):  # an index of issues: step into one of them
                hops = [u for u, _ in page_links(url, raw.decode("utf-8", "ignore"), feed["via_pattern"])]
                if not hops:
                    continue
                url = rng.choice(hops)
                raw = http_get(url)
        except Exception as exc:
            log.info("archive page skipped: %s (%s)", url, str(exc)[:60])
            continue
        head = raw[:800].lower()
        if b"<rss" in head or b"<feed" in head or b"<rdf" in head:
            found = parse_feed(feed, raw)
        else:
            found = []
            external = bool(feed.get("external"))  # a curator's list: the pieces live on other sites
            for link, text in page_links(url, raw.decode("utf-8", "ignore"), feed.get("link_pattern", "."), external):
                m = None if external else year_rx.search(link)
                year = int(m.group(1)) + int(feed.get("year_offset", 0)) if m else None
                if year and not 1850 <= year <= today_et().year:  # an issue number that only looked like a year
                    year = None
                slug = link.rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("-", " ")
                kind = re.search(r"/(poetry|poems?|fiction|interviews?)/", link)
                category = {"poe": "poetry", "fic": "fiction", "int": "interview"}[kind.group(1)[:3]] if kind else feed.get("category", "")
                found.append({
                    "title": text[:200] or slug.title(), "url": link,
                    "source": site_name(link) if external else source, **({"via": feed["name"]} if external else {}),
                    "category": category, "access": feed.get("access", ""), "author": "",
                    "published": year_iso(year) if year else "", "year_only": True,
                    "summary": "", "words": 0, "crawled": True,
                })
        rng.shuffle(found)
        items += found[: int(feed.get("max_items", 8))]
    for i in items:
        i["archive"] = i["back_issue"] = True
    return items


def fetch_page_source(feed: dict) -> list[dict]:
    """For blogs with no usable RSS: find post links on the index page and scrape each new one once.
    With `external: true` the page is a curator's (Arts & Letters Daily): the links lead to other
    publications, and each piece is credited to the site it is on."""
    base = feed["url"]
    page = http_get(base).decode("utf-8", "ignore")
    external = bool(feed.get("external"))
    links = [u for u, _ in page_links(base, page, feed.get("link_pattern", "."), external=external)]

    known = PAGE_CACHE.setdefault(base, {})
    first_crawl = not known
    items = []
    for url in links[:40]:
        meta = known.get(url)
        if meta and meta.get("skip"):
            continue
        if meta is None:
            try:
                meta = scrape_post(url)
            except Exception as exc:
                log.warning("couldn't scrape %s (%s)", url, exc)
                if external:  # a site that refuses us today will refuse us tomorrow; don't ask again
                    known[url] = {"skip": True}
                continue
            published = None
            if meta["published"]:
                try:
                    published = dateparser.parse(meta["published"])
                    published = published if published.tzinfo else published.replace(tzinfo=dt.timezone.utc)
                except (ValueError, OverflowError):
                    published = None
            # Undated posts count as "published" when first noticed, except on the very
            # first crawl, so adding a blog doesn't dump its whole back catalog on you.
            meta["published"] = (published or (EPOCH if first_crawl else now_utc())).isoformat()
            known[url] = meta
        source = (meta.get("site") or site_name(url)) if external else feed.get("source") or feed["name"]
        items.append({
            "title": clean_title(meta["title"], source), "url": url, "source": source,
            **({"via": feed["name"]} if external else {}),
            "category": feed.get("category", ""), "access": feed.get("access", ""),
            "author": clean_author(meta.get("author", ""), source),
            "published": meta["published"], "summary": meta.get("summary", ""), "words": meta.get("words", 0),
        })
    return items


def fetch_feed(feed: dict) -> list[dict]:
    try:
        if feed.get("type") == "page":
            return fetch_page_source(feed)
        if feed.get("type") == "archive":
            return fetch_archive_source(feed)
        return parse_feed(feed, http_get(feed["url"]))
    except Exception as exc:  # one bad feed shouldn't sink the digest
        log.warning("feed failed: %s (%s)", feed["name"], exc)
        return []


def gather_candidates(feeds: list[dict], seen: dict, fetcher=fetch_feed) -> tuple[list[dict], int]:
    with ThreadPoolExecutor(max_workers=16) as pool:
        all_items = [i for items in pool.map(fetcher, feeds) for i in items]

    unseen, urls = [], set()
    for item in all_items:
        if item["url"] in seen or item["url"] in urls:
            continue
        urls.add(item["url"])
        unseen.append(item)

    # Magazines that publish a whole issue at once (LRB, NYRB) set window_days, so the issue
    # stays eligible until the next one instead of vanishing after two days.
    by_name = {f.get("source") or f["name"]: f for f in feeds}
    own_hours = lambda i: 24 * by_name.get(i["source"], {}).get("window_days", 0)

    def within(hours):
        now = now_utc()
        return [i for i in unseen if dt.datetime.fromisoformat(i["published"])
                >= now - dt.timedelta(hours=max(hours, own_hours(i)))]

    window = LOOKBACK_HOURS
    candidates = within(window)
    if len(candidates) < MIN_CANDIDATES:
        window = EXPANDED_LOOKBACK_HOURS
        candidates = within(window)
    candidates.sort(key=lambda i: i["published"], reverse=True)
    per_source: dict[str, int] = {}
    capped = []
    for c in candidates:
        per_source[c["source"]] = per_source.get(c["source"], 0) + 1
        if per_source[c["source"]] <= by_name.get(c["source"], {}).get("max_items", MAX_PER_SOURCE):
            capped.append(c)
    candidates = capped
    log.info("%d items fetched, %d candidates in last %dh", len(all_items), len(candidates), window)
    return candidates[:MAX_CANDIDATES], window


def vintage(c: dict) -> bool:
    """From the archives: ARCHIVE_YEARS old or more, or an undated piece out of a back issue.
    (A piece from four months ago is not new, but it is not an archive discovery either.)"""
    year = (c.get("published") or "")[:4]
    return bool(c.get("archive")) and (int(year) <= today_et().year - ARCHIVE_YEARS if year.isdigit() else bool(c.get("crawled")))


def gather_literary(feeds: list[dict], seen: dict, fetcher=fetch_feed) -> list[dict]:
    """Candidates for the Literary tab, where age doesn't count against a piece.

    Two pools: what the magazines published lately, and whatever today's dip into their
    archives turned up (plus older items still sitting in the feeds). Each is sampled at
    random rather than newest-first, a few per source, so no magazine or month dominates."""
    with ThreadPoolExecutor(max_workers=16) as pool:
        all_items = [i for items in pool.map(fetcher, feeds) for i in items]
    host_access = {site_name(f["url"]): f["access"] for f in feeds if f.get("access")}
    windows = {f.get("source") or f["name"]: f.get("window_days", LITERARY_WINDOW_DAYS) for f in feeds}
    caps = {f.get("source") or f["name"]: f.get("max_items", 6) for f in feeds if f.get("type") != "archive"}
    now, rng = now_utc(), random.Random(f"{today_et():%Y-%m-%d}")
    rng.shuffle(all_items)

    new, old, stale, urls, per_source = [], [], [], set(), {}
    for item in all_items:
        if item["url"] in seen or item["url"] in urls:
            continue
        urls.add(item["url"])
        item["access"] = item.get("access") or host_access.get(site_name(item["url"]), "")
        if item["published"] == EPOCH.isoformat():  # a page-type source's undated back catalogue
            item["published"] = ""
        fresh = bool(item["published"]) and not item.get("archive") and (
            dt.datetime.fromisoformat(item["published"]) >= now - dt.timedelta(days=windows.get(item["source"], LITERARY_WINDOW_DAYS)))
        if not fresh:
            item["archive"] = True
        # Three pools: new pieces, back issues we went looking for, and older items that
        # just happen to still be in a feed (allowed in, but only a couple per source).
        kind = "new" if fresh else "back" if item.pop("back_issue", False) else "stale"
        key = (item["source"], kind)
        per_source[key] = per_source.get(key, 0) + 1
        if per_source[key] <= {"new": caps.get(item["source"], 6), "back": 30, "stale": 2}[kind]:
            {"new": new, "back": old, "stale": stale}[kind].append(item)
    # Of the back issues, the genuinely old come first: they are the scarce ones.
    old.sort(key=lambda i: not vintage(i))  # stable, so still random within each group
    new = new[:LITERARY_MAX_NEW]
    old = (old[:LITERARY_MAX_OLD - 40] + stale[:max(40, LITERARY_MAX_OLD - len(old))])[:LITERARY_MAX_OLD]
    candidates = new + old
    log.info("%d items fetched, %d literary candidates (%d recent, %d older, of which %d from the archives proper)",
             len(all_items), len(candidates), len(new), len(old), sum(map(vintage, candidates)))
    return candidates


# --------------------------------------------------------------------------- feedback

def github_api(method: str, path: str, body: dict | None = None):
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        return None
    url = f"https://api.github.com/repos/{repo}{path}"
    req = urllib.request.Request(
        url,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read() or b"null")


def parse_feedback_issue(body: str) -> dict | None:
    m = re.search(r"```json\s*(\{.*?\})\s*```", body or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(data.get("votes", []), list) or not isinstance(data.get("library", []), list):
        return None
    return data if ("votes" in data or "library" in data) else None


def ingest_feedback_issues() -> tuple[list[dict], list[dict]]:
    """Pull 'Digest feedback' issues opened by the repo owner, close them.
    Returns (votes, library operations), oldest issue first."""
    owner = os.environ.get("GITHUB_REPOSITORY_OWNER", "").lower()
    try:
        issues = github_api("GET", "/issues?state=open&per_page=50") or []
    except Exception as exc:
        log.warning("couldn't list feedback issues: %s", exc)
        return [], []

    new, library_ops = [], []
    for issue in sorted(issues, key=lambda i: i["number"]):
        if "pull_request" in issue or not issue.get("title", "").startswith(FEEDBACK_ISSUE_PREFIX):
            continue
        # Public repo: anyone can open an issue. Only trust the owner's.
        if issue["user"]["login"].lower() != owner and issue.get("author_association") != "OWNER":
            log.info("ignoring feedback issue #%s from %s", issue["number"], issue["user"]["login"])
            continue
        data = parse_feedback_issue(issue.get("body", ""))
        if not data:
            log.warning("feedback issue #%s has no parseable JSON", issue["number"])
            continue
        for v in data.get("votes", []):
            if v.get("vote") not in ("up", "down") or not v.get("url"):
                continue
            new.append({
                "date": data.get("date", ""),
                "issue": issue["number"],
                "url": v["url"],
                "title": str(v.get("title", ""))[:300],
                "source": str(v.get("source", ""))[:100],
                "vote": v["vote"],
                "tags": [str(t)[:40] for t in v.get("tags", [])][:10],
                "note": str(v.get("note", ""))[:500],
                "wildcard": bool(v.get("wildcard")),
            })
        for item in data.get("library", []):
            if isinstance(item, dict) and item.get("url"):
                library_ops.append({**item, "date": data.get("date", "")})
        try:
            n_votes, n_lib = len(data.get("votes", [])), len(data.get("library", []))
            github_api("POST", f"/issues/{issue['number']}/comments",
                       {"body": f"Ingested {n_votes} vote(s) and {n_lib} library change(s)."})
            github_api("PATCH", f"/issues/{issue['number']}", {"state": "closed"})
        except Exception as exc:
            log.warning("couldn't close issue #%s: %s", issue["number"], exc)
    log.info("ingested %d feedback votes, %d library changes", len(new), len(library_ops))
    return new, library_ops


def apply_library_ops(library: dict, ops: list[dict]) -> dict:
    """Add, move or remove reading-list items. list = "later" | "saved"; anything else removes."""
    for op in ops:
        url = str(op["url"])
        if op.get("list") in LIBRARY_LISTS:
            prev = library.get(url, {})
            library[url] = {
                "url": url,
                "title": str(op.get("title") or prev.get("title") or url)[:300],
                "source": str(op.get("source") or prev.get("source") or "")[:100],
                "category": str(op.get("category") or prev.get("category") or "")[:40],
                "why_it_matters": str(op.get("why_it_matters") or prev.get("why_it_matters") or "")[:400],
                "list": op["list"],
                "added": prev.get("added") or op.get("date") or now_utc().strftime("%Y-%m-%d"),
            }
        else:
            library.pop(url, None)
    return library


def format_library_examples(library: dict, limit: int = 20) -> str:
    items = sorted(library.values(), key=lambda i: i["added"])[-limit:]
    label = {"saved": "SAVED to keep", "later": "SAVED to read later"}
    return "\n".join(f'- {label[i["list"]]}: "{i["title"]}" ({i["source"]})' for i in items)


def source_stats(feedback: list[dict]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for f in feedback:
        s = stats.setdefault(f["source"], {"up": 0, "down": 0})
        s[f["vote"]] += 1
    return stats


def format_feedback_examples(feedback: list[dict], limit: int = 25) -> str:
    lines = []
    for f in feedback[-limit:]:
        mark = "LIKED" if f["vote"] == "up" else "DISLIKED"
        why = ", ".join(f.get("tags", []))
        note = f' — "{f["note"]}"' if f.get("note") else ""
        wild = " [was the wildcard]" if f.get("wildcard") else ""
        lines.append(f'- {mark}: "{f["title"]}" ({f["source"]}){wild}' + (f" because: {why}" if why else "") + note)
    return "\n".join(lines)


# --------------------------------------------------------------------------- LLM

STANDARDS = """Judge every candidate on:
- Technical depth or intellectual depth: does it actually explain, argue, or show something?
- Novel insight: would a well-read, curious reader learn something they don't already know?
- Quality of writing: a strong voice and a real idea beat a competent summary.

Strictly reject: product announcements and launches, funding/earnings news, superficial AI hype, \
listicles, surface-level news, clickbait, link roundups, and pieces that only summarize other work. \
Excerpts are just excerpts; judge the piece they describe, not the excerpt's polish.

Every pick must stand alone. Reject later installments of a series, follow-ups, replies, errata \
and mid-course lecture notes: anything a reader can't follow without an earlier piece they \
probably haven't read (cues: "Part 2", "in the last article", "continuing from", a numbered \
lecture). Candidates the system suspects of this carry a "series:" line. Only pick one if it is \
clearly the first part or plainly self-contained.
"""

EDITOR_INSTRUCTIONS = """You are the editor of a one-reader morning digest. Your job is to pick the \
{n} pieces most worth this reader's time today from the candidates below. Where a candidate has a \
"text:" field it is the opening of the article itself (possibly cut short, or cut off by a \
paywall); read it and judge the real piece.

{scope}

{standards}
Pick exactly {n}: {core} that fit the reader's interests, plus exactly 1 WILDCARD — {wildcard} \
that they'd likely never have looked for but would be glad they read. Mark it wildcard=true. \
Favor depth over recency.

The mix matters. {mix}
Rotate: if <recent_picks> shows a field hasn't appeared for a few days and it has a worthy \
candidate today, prefer it over one that ran yesterday. Quality still rules: never fill a slot \
with a weak piece just to cover a field. Never pick two pieces from the same source.

For each pick, write why_it_matters: ONE line (max ~25 words) — the concrete reason to read it, \
naming the key idea or takeaway. No hype words, no "this article".
Score each 1-10 for how strongly you'd recommend it to this reader. Order picks best first, \
wildcard last.

<reader_taste>
{taste}
</reader_taste>
{learned}{examples}{sources}{recent}"""

SHORTLIST_INSTRUCTIONS = """You are the first-pass editor of a one-reader morning digest. From the \
candidates below, choose the {m} that most deserve a full read by the final editor, who will read \
each one's text and pick {n} ({core} spread across the reader's fields, and 1 wildcard from outside \
them). You only see excerpts, so keep anything that might be excellent and drop anything that is \
clearly not.

{scope}

{standards}
Cover the range rather than stacking one topic. Where worthy candidates exist, include \
{shortlist} At most 2 from any one source. Return candidate ids, best first.

<reader_taste>
{taste}
</reader_taste>
{learned}{examples}{sources}{recent}"""

LITERARY_STANDARDS = """The one question: is this a remarkable piece of writing that a curious, thoughtful \
reader would be delighted to discover?

Prize: prose that is a pleasure in itself and a voice that could be no one else's; originality of \
thought; substance and depth; literary or artistic merit; staying power; the capacity to start a \
train of thought; and bringing the reader something genuinely new to them.
Pass over: news coverage and commentary on the week's events, shallow opinion, clickbait, book \
announcements and publicity, listicles, "best of" roundups, plot-summary reviews, podcast and event \
notices, and anything whose only claim is that it is recent, popular or by someone famous. Prestige \
is not quality: a wonderful essay from an obscure magazine beats a routine one from a great one.

AGE IS NOT A FACTOR. An essay from 1985 or a story from 1962 competes on equal terms with one \
published this week. Never prefer a piece because it is new; never mark one down because it is old. \
Candidates marked "archive: yes" are {years} or more years old, or come undated from a magazine's back issues.

Three kinds of writing matter about equally, and none may crowd out the others:
A. Essays, ideas and long-form nonfiction: philosophy and the history of ideas; history, society \
and culture; art, music, cinema, architecture; personal essays and memoir; narrative reportage; now \
and then science or mathematics seen through a humanist's eyes.
B. Criticism: writing about novels, poems, plays and their authors; review-essays that use a book \
as the start of an argument of their own; literary history; essays on language, style and form; \
interviews with writers about how they work.
C. Fiction and poetry themselves: short stories, self-contained excerpts, poems old and new, \
experimental work, literature in translation, unknown writers alongside famous ones.

Wander. The pieces need not connect, and odd neighbours are welcome: a philosophy of friendship \
beside a Japanese short story beside a poem beside something on a forgotten movement. Range across \
subjects, countries and traditions, periods and forms. The reader is an engineer; do NOT cater to \
that, and do not chase what they have liked before. The point is what they didn't know to look for.
"""

LITERARY_EDITOR = """You are the literary editor of a one-reader daily: the friend who reads \
everything and now and then says, "I came across something extraordinary. You really ought to read \
this." From the candidates below, choose up to {n} pieces. Fewer is fine, and better than padding. \
Each candidate's "text:" is the opening of the piece itself (possibly cut off by length or a paywall). \
Judge the writing you can actually see.

{standards}
The mix for today, as a guide and not a quota:
- at least 2 pieces of fiction or poetry (C must not be squeezed out), and at least 1 of them a \
POEM whenever a poem worth reading is among the candidates. Do not pick more than 2 short stories,
- 1 or 2 pieces of criticism, the rest essays and nonfiction,
- REQUIRED: at least {min_old} of your picks must be marked "archive: yes", and 3 is better. This \
is the one hard rule. The reader can find this week's writing anywhere; the archive is what only \
you can bring them. Leave a new piece out to make room if you must,
- exactly 1 WILDCARD (wildcard=true): the strangest, most beautiful or most provoking thing here, \
the one nobody would have predicted,
- exactly 1 FEATURED piece (featured=true): the one you would press on the reader first.
No two picks by the same author or from the same publication. Don't repeat an author, subject or \
publication that <recent_picks> shows ran in the last few days. Where two pieces are equally good, \
prefer the one the reader can open: access "free" over "limited" over "library" or "paid". An \
exceptional paywalled piece still belongs.

For each pick:
- form: what it is (essay, criticism, review, fiction, poetry, interview, reportage, memoir, \
history, philosophy, other).
- why_it_matters: an editor's introduction of two or three sentences, 55 words at most. Its job is \
to make the reader want to open the piece, not to stand in for it. Say what kind of thing this is \
and what is alive in it: the voice, the angle, the surprise. No summary, no list of takeaways, no \
spoilers for fiction, no adjectives like "stunning" or "must-read". Write ONLY from the text you \
were given. If you were shown just an opening, describe the opening and the manner, and do not guess \
where the piece goes. Never state a fact about the piece that isn't in front of you.
- score 1-10: how hard you'd press it on the reader.
Order picks with the featured one first and the wildcard last.

<editorial_brief>
{taste}
</editorial_brief>
{examples}{recent}"""

LITERARY_SHORTLIST = """You are the first reader for the literary editor of a one-reader daily. \
From the candidates below, choose the {m} most worth the editor's time. The editor will read the \
opening of each and keep up to {n}. You see only a title, an author, a publication, a year and \
sometimes an excerpt, so use what you know of the writer and the magazine, keep anything that might \
be extraordinary, and take chances on names you don't recognise.

{standards}
{pool}
Make the shortlist wide: roughly a third fiction and poetry (with at least 2 poems or groups of \
poems, when there are any), a third criticism (including writers' interviews), a third essays and \
nonfiction. Include a few true long shots. At most 2 from any one publication, and \
no two by the same author. Skip tables of contents, letters pages, mastheads, contributor notes, \
advertisements and anything that is plainly not a piece of writing. Return candidate ids, best first.

<editorial_brief>
{taste}
</editorial_brief>
{examples}{recent}"""

LITERARY_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "integer"},
                    "form": {"type": "string", "enum": list(FORMS)},
                    "why_it_matters": {"type": "string"},
                    "featured": {"type": "boolean"},
                    "wildcard": {"type": "boolean"},
                },
                "required": ["id", "score", "form", "why_it_matters", "featured", "wildcard"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["picks"],
    "additionalProperties": False,
}
SECTIONS["literary"].update(schema=LITERARY_SCHEMA, editor=LITERARY_EDITOR, first_pass=LITERARY_SHORTLIST)

SHORTLIST_SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ids"],
    "additionalProperties": False,
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "integer"},
                    "why_it_matters": {"type": "string"},
                    "wildcard": {"type": "boolean"},
                },
                "required": ["id", "score", "why_it_matters", "wildcard"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["picks"],
    "additionalProperties": False,
}


def build_system_prompt(taste: str, learned: str, feedback: list[dict], library: dict | None = None,
                        recent: str = "", shortlist: bool = False, section: str = "stem",
                        pool: str = "", m: int = 0) -> str:
    learned_block = f"\n<learned_from_feedback>\n{learned.strip()}\n</learned_from_feedback>\n" if learned.strip() else ""
    examples = "\n".join(x for x in (format_feedback_examples(feedback), format_library_examples(library or {})) if x)
    examples_block = (
        "\n<recent_reactions>\nThe reader's recent reactions to past picks. Use the reasons, "
        "not just the votes. Saving a piece is a strong signal of interest, even unread."
        f"\n{examples}\n</recent_reactions>\n" if examples else ""
    )
    stats = {k: v for k, v in source_stats(feedback).items() if v["up"] + v["down"] >= 3}
    sources_block = ""
    if stats:
        rows = "\n".join(f"- {k}: {v['up']} liked, {v['down']} disliked" for k, v in sorted(stats.items()))
        sources_block = f"\n<source_track_record>\n{rows}\n</source_track_record>\n"
    recent_block = (
        "\n<recent_picks>\nWhat ran in the last few days, so today's mix can differ.\n"
        f"{recent.strip()}\n</recent_picks>\n" if recent.strip() else ""
    )
    sec = SECTIONS[section]
    if "editor" in sec:  # the Literary tab has its own editor, and deliberately little personalisation
        examples_block = (
            "\n<recent_reactions>\nHow the reader reacted to earlier picks. Use this with a light hand: "
            "it shows where the bar is (what they found shallow or badly written), not which subjects to "
            f"repeat. Do not narrow the selection toward what they liked.\n{examples}\n</recent_reactions>\n"
            if examples else "")
        pool_note = {
            "new": "Every candidate in this batch is recent. A second batch, from the archives, is shortlisted separately.",
            "old": "Every candidate in this batch comes from the archives: back issues from many decades. Choose "
                   "what has lasted, and spread your choices across decades rather than staying near the present.",
        }.get(pool, "")
        return (sec["first_pass"] if shortlist else sec["editor"]).format(
            n=sec["n"], m=m or sec["shortlist_n"], taste=taste.strip(), pool=pool_note,
            standards=LITERARY_STANDARDS.format(years=ARCHIVE_YEARS), min_old=LITERARY_MIN_OLD,
            examples=examples_block, recent=recent_block)
    template = SHORTLIST_INSTRUCTIONS if shortlist else EDITOR_INSTRUCTIONS
    return template.format(
        n=TOP_N, core=TOP_N - 1, m=SHORTLIST_N, standards=STANDARDS, taste=taste.strip(),
        scope=sec["scope"], wildcard=sec["wildcard"], shortlist=sec["shortlist"],
        mix=sec["mix"].format(core=TOP_N - 1, fields=sec["fields"]),
        learned=learned_block, examples=examples_block, sources=sources_block, recent=recent_block,
    )


def build_user_prompt(candidates: list[dict], shortlist: bool = False, section: str = "stem", m: int = 0) -> str:
    sec = SECTIONS[section]
    rows = []
    for i, c in enumerate(candidates):
        length = f"~{c['words']} words" if c["words"] else "length unknown"
        # the Literary first pass sees ~600 candidates, so each gets a shorter excerpt
        cut = 300 if shortlist and "editor" in sec else 600
        body = f"text: {c['text']}" if c.get("text") else f"excerpt: {c['summary'][:cut] or '(none)'}"
        when = c["published"][:4] if c.get("year_only") else c["published"][:10]
        extra = "".join(f"{k}: {v}\n" for k, v in (
            ("found via", c.get("via")), ("access", c.get("access")), ("archive", "yes" if vintage(c) else "")) if v)
        rows.append(
            f'<candidate id="{i}">\n'
            f"title: {c['title']}\nsource: {c['source']} ({c['category'] or 'general'})\n"
            f"author: {c['author'] or 'unknown'}\npublished: {when or 'unknown'}\n{length}\n{extra}"
            + ("series: looks like a later installment; needs earlier parts\n" if later_installment(c) else "") +
            f"{body}\n</candidate>"
        )
    ask = (f"Return the ids of your {m or sec['shortlist_n']} shortlisted candidates as JSON." if shortlist
           else f"Return your picks as JSON by candidate id ({'up to ' if 'editor' in sec else ''}{sec['n']}).")
    return f"{len(candidates)} candidates:\n\n" + "\n\n".join(rows) + f"\n\n{ask}"


def validate_shortlist(raw: str, candidates: list[dict], limit: int = SHORTLIST_N + 4) -> list[dict]:
    out, used, per_source = [], set(), {}
    for idx in json.loads(raw).get("ids", []):
        if not isinstance(idx, int) or idx in used or not 0 <= idx < len(candidates):
            continue
        used.add(idx)
        c = candidates[idx]
        per_source[c["source"]] = per_source.get(c["source"], 0) + 1
        if per_source[c["source"]] <= 2:
            out.append(c)
    return out[:limit]


# The link a curator's blurb gives to the piece itself ("Read the story").
READ_LINK = re.compile(r"read (?:the|this) (?:story|essay|piece|article|interview|poem|excerpt|feature|profile|review)|read more at", re.I)


def fetch_full_text(candidates: list[dict], fetch=http_get) -> None:
    """Read the opening of each shortlisted article, so the final pick judges the piece, not its blurb.

    For pieces found by crawling an archive, this is also where the real title, author and date
    come from (the page's own metadata), and it doubles as the check that the link is a real article."""
    def read(c):
        try:
            page = fetch(c["url"], timeout=12).decode("utf-8", "ignore")
            if c.get("follow"):  # a curator's post about a piece published elsewhere: go to the original
                target = next((u for u, text in page_links(c["url"], page, ".", external=True)
                               if READ_LINK.search(text)), None)
                if target:
                    target = re.sub(r"[?&](?:src|utm_[a-z]+|ref)=[^&#]*", "", target)
                    page = fetch(target, timeout=12).decode("utf-8", "ignore")
                    meta_title = meta_tag(page, "og:title", "twitter:title")
                    # the blurb's author and date are the curator's, not the piece's
                    c.update(url=target, via=c["source"], access="", crawled=True, author="", published="",
                             source=meta_tag(page, "og:site_name") or site_name(target))
                    if meta_title:
                        c["title"] = meta_title
        except Exception as exc:
            log.info("couldn't read %s (%s); judging it from its excerpt", c["url"], exc)
            return
        if c.get("crawled"):
            if c.get("via"):
                c["source"] = meta_tag(page, "og:site_name") or c["source"]
            title = meta_tag(page, "og:title", "twitter:title")
            c["title"] = clean_title(title or c["title"], c["source"])
            split_byline(c)
            c["author"] = clean_author(c["author"] or meta_tag(page, "author", "article:author", "parsely-author", "dc.creator"),
                                       c["source"])
            c["summary"] = c["summary"] or meta_tag(page, "og:description", "description")
            stamp = meta_tag(page, "article:published_time", "datePublished", "parsely-pub-date", "dc.date", "date")
            try:
                d = dateparser.parse(stamp) if stamp else None
                if d and 1800 < d.year <= now_utc().year and (not c["published"] or int(c["published"][:4]) == d.year):
                    c["published"] = (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).isoformat()
                    c["year_only"] = False
            except (ValueError, OverflowError):
                pass
        m = re.search(r"(?is)<article.*?</article>", page)
        words = strip_html(m.group(0) if m else page).split()
        if len(words) >= 200:
            c["text"] = " ".join(words[:FULL_TEXT_WORDS])
            c["words"] = max(c.get("words") or 0, len(words))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(read, candidates))


# Later parts of a series read badly on their own (a "CKKS, part 4" with no parts 1-3).
SERIES_TITLE = re.compile(
    r"\b(?:part|pt\.?|lecture|episode|chapter|notes?|week)\s*(?:[2-9]|\d{2,}|ii+|iv|v|vi+|two|three|four|five)\b"
    r"|\((?:continued|cont\.?)\)|\bfollow[- ]up\b|\b(?:revisited|redux)\b", re.I)
SERIES_EXCERPT = re.compile(
    r"\b(?:in|from) (?:the|my|our) (?:last|previous|prior|earlier) (?:article|post|part|installment|lecture|essay|entry)\b"
    r"|\b(?:last time|previously),? we\b|\bcontinu(?:es|ing) (?:from|our|my) "
    r"|\bthis is part (?!1\b|one\b)\w+ (?:of|in)\b", re.I)


def later_installment(c: dict) -> bool:
    return bool(SERIES_TITLE.search(c["title"]) or SERIES_EXCERPT.search(c["summary"][:600]))


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def call_llm(system: str, user: str, schema: dict | None = None) -> str:
    import anthropic

    client = anthropic.Anthropic()
    kwargs = {"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        **kwargs,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"model refused: {getattr(resp, 'stop_details', None)}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("model hit max_tokens")
    return next(b.text for b in resp.content if b.type == "text")


def validate_picks(raw: str, candidates: list[dict], n: int = TOP_N) -> list[dict]:
    """Map the model's id-based picks back onto real candidates. Never trust model-written URLs."""
    data = json.loads(raw)
    picks, used, sources = [], set(), set()
    for p in data.get("picks", []):
        try:
            idx = int(p["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if idx in used or not 0 <= idx < len(candidates):
            continue
        used.add(idx)
        c = candidates[idx]
        if c["source"] in sources:  # one pick per source, whatever the model says
            continue
        sources.add(c["source"])
        picks.append({
            **c,
            "score": max(1, min(10, int(p.get("score", 5)))),
            "why_it_matters": str(p.get("why_it_matters", "")).strip(),
            "wildcard": bool(p.get("wildcard")),
            **({"form": p["form"] if p.get("form") in FORMS else "other", "featured": bool(p.get("featured"))}
               if "form" in p else {}),
        })
    # Keep at most one wildcard, and put it last.
    wild = [p for p in picks if p["wildcard"]][:1]
    core = [p for p in picks if not p["wildcard"]]
    for p in core:
        p["wildcard"] = False
    picks = (core[: n - len(wild)] + wild)[:n]
    if any("featured" in p for p in picks):  # exactly one featured piece, never the wildcard
        lead = next((p for p in picks if p.get("featured") and not p["wildcard"]), picks[0])
        for p in picks:
            p["featured"] = p is lead
    return picks


def readable(c: dict) -> bool:
    """Enough of the piece in hand to introduce it honestly."""
    return bool(c.get("text")) or word_count(c.get("summary", "")) >= 40


def rank(candidates: list[dict], taste: str, learned: str, feedback: list[dict],
         use_llm: bool, llm=call_llm, library: dict | None = None,
         recent: str = "", read_text=None, section: str = "stem") -> tuple[list[dict], str]:
    """Returns (picks, label describing how they were chosen).

    Two passes when read_text is given: shortlist from excerpts, then read the shortlisted
    articles and pick from those. If the first pass fails, it picks from excerpts alone."""
    sec = SECTIONS[section]
    n, m, literary = sec["n"], sec["shortlist_n"], "editor" in sec
    schema = sec.get("schema", OUTPUT_SCHEMA)
    prompt = lambda shortlist=False: build_system_prompt(taste, learned, feedback, library, recent,
                                                         shortlist=shortlist, section=section)
    if use_llm and candidates:
        try:
            pool, how = candidates, ""
            if read_text and len(candidates) > m:
                try:
                    if literary:
                        # Recent and archive pieces are shortlisted apart, so that fresh
                        # writing can't crowd the back issues out before anyone reads them.
                        short = []
                        for kind, group in (("new", [c for c in candidates if not vintage(c)]),
                                            ("old", [c for c in candidates if vintage(c)])):
                            if not group:
                                continue
                            raw = llm(build_system_prompt(taste, learned, feedback, library, recent, shortlist=True,
                                                          section=section, pool=kind, m=m // 2),
                                      build_user_prompt(group, True, section, m // 2), SHORTLIST_SCHEMA)
                            short += validate_shortlist(raw, group, m // 2 + 2)
                    else:
                        raw = llm(prompt(shortlist=True), build_user_prompt(candidates, True, section), SHORTLIST_SCHEMA)
                        short = validate_shortlist(raw, candidates, m + 4)
                    if len(short) >= n:
                        read_text(short)
                        n_read = sum(1 for c in short if c.get("text"))
                        how = f", which read {n_read} of {len(short)} shortlisted pieces"
                        # The Literary editor may only introduce what it has actually read.
                        pool = [c for c in short if readable(c)] if literary else short
                    else:
                        log.warning("shortlist too short (%d); picking from excerpts", len(short))
                except Exception as exc:
                    log.warning("shortlist pass failed: %s; picking from excerpts", exc)
            if literary and pool is candidates:
                pool = [c for c in candidates if readable(c)][:120]
            ask = build_user_prompt(pool, False, section)
            raw = llm(prompt(), ask, schema)
            picks = validate_picks(raw, pool, n)
            need = min(LITERARY_MIN_OLD, sum(map(vintage, pool))) if literary else 0
            if picks and sum(map(vintage, picks)) < need:  # the one hard rule; ask once more
                log.info("literary: only %d archive picks, asking again for %d", sum(map(vintage, picks)), need)
                try:
                    raw = llm(prompt(), ask + f"\n\nA first selection had too few archive pieces. At least {need} of "
                              'your picks MUST be candidates marked "archive: yes". Choose again.', schema)
                    again = validate_picks(raw, pool, n)
                    if sum(map(vintage, again)) > sum(map(vintage, picks)):
                        picks = again
                except Exception as exc:
                    log.warning("second literary pass failed: %s", exc)
            if picks:
                if len(picks) < n and not literary:  # top up: shortlist first, then newest unpicked items
                    picked = {p["url"] for p in picks}
                    taken = {p["source"] for p in picks}
                    rest = []
                    for c in pool + candidates:
                        if c["url"] not in picked and c["source"] not in taken and not later_installment(c):
                            picked.add(c["url"]); taken.add(c["source"]); rest.append(c)
                    picks += fallback_picks(rest, n - len(picks))
                    picks.sort(key=lambda p: p["wildcard"])  # stable: wildcard stays last
                for p in picks:
                    p.pop("text", None)
                return picks, f"Ranked by {ANTHROPIC_MODEL}{how}"
            log.warning("LLM returned no usable picks; falling back")
        except Exception as exc:
            log.warning("LLM ranking failed: %s; falling back", exc)
    reason = "no API key set" if not use_llm else "ranking failed"
    newest = sorted((c for c in candidates if not c.get("archive")), key=lambda c: c["published"], reverse=True)
    return fallback_picks(newest if literary else candidates, n), f"Newest items ({reason})"


def fallback_picks(candidates: list[dict], n: int) -> list[dict]:
    out = []
    for c in candidates[:n]:
        summary = c["summary"]
        first = re.split(r"(?<=[.!?])\s", summary, maxsplit=1)[0] if summary else ""
        out.append({**c, "score": None, "wildcard": False,
                    "why_it_matters": (first[:220] + "…") if len(first) > 220 else (first or "No summary available.")})
    return out


# --------------------------------------------------------------------------- learned taste

LEARN_PROMPT = """Below is the reader's stated taste profile and their reactions to past digest picks \
(liked/disliked, with reason tags and notes). Write a short "learned preferences" note — at most 8 \
bullet points — capturing patterns in the feedback that refine or go beyond the stated profile: \
topics, sources, lengths, styles, and what kinds of wildcard picks land. Be specific and concrete. \
Don't restate the profile; only add what the feedback teaches. If feedback contradicts the profile, \
say so. Plain markdown bullets, no preamble."""


def maybe_update_learned_taste(use_llm: bool, taste: str, feedback: list[dict], meta: dict,
                               llm=call_llm) -> bool:
    last = meta.get("learned_updated")
    count_at_last = meta.get("learned_feedback_count", 0)
    due = not last or (now_utc() - dt.datetime.fromisoformat(last)).days >= 7
    if not use_llm or not due or len(feedback) - count_at_last < 5:
        return False
    try:
        text = llm(LEARN_PROMPT,
                   f"<profile>\n{taste}\n</profile>\n\n<reactions>\n{format_feedback_examples(feedback, 200)}\n</reactions>")
    except Exception as exc:
        log.warning("learned-taste update failed: %s", exc)
        return False
    stamp = now_utc().strftime("%Y-%m-%d")
    LEARNED_PATH.write_text(
        f"# Learned from your feedback\n\n_Auto-generated weekly from {len(feedback)} votes. "
        f"Last updated {stamp}. Edit taste.md, not this file._\n\n{text.strip()}\n"
    )
    meta.update(learned_updated=now_utc().isoformat(), learned_feedback_count=len(feedback))
    log.info("learned taste updated")
    return True


# --------------------------------------------------------------------------- archive

ARCHIVE_FIELDS = ("url", "title", "source", "category", "section", "author", "why_it_matters", "wildcard", "score",
                  "minutes", "form", "featured", "published", "year_only", "archive", "crawled", "access", "via")


def today_et() -> dt.datetime:
    return now_utc().astimezone(ZoneInfo("America/New_York"))


def load_archive() -> list[dict]:
    """Past digests, newest first. Each is {date, method, n_candidates, picks: [...]}."""
    days = [read_json(f, None) for f in sorted(ARCHIVE_DIR.glob("*.json"), reverse=True)]
    return [d for d in days if isinstance(d, dict) and d.get("date") and isinstance(d.get("picks"), list)]


def page_order(picks: list[dict]) -> list[dict]:
    """STEM then Literary, each with its wildcard last."""
    order = list(SECTIONS)
    return sorted(picks, key=lambda p: (order.index(pick_section(p)), bool(p.get("wildcard"))))


def archive_entry(picks: list[dict], method: str, n_candidates: int) -> dict:
    return {
        "date": today_et().strftime("%Y-%m-%d"),
        "method": method,
        "n_candidates": n_candidates,
        "picks": [{k: p[k] for k in ARCHIVE_FIELDS if p.get(k) is not None} for p in page_order(picks)],
    }


def format_recent_picks(archive: list[dict], section: str, days: int = 4) -> str:
    lines = []
    for day in archive[:days]:
        picks = [p for p in day["picks"] if pick_section(p) == section]
        if not picks:
            continue
        if section == "literary":  # what matters here is not repeating a writer, a magazine or a subject
            items = "; ".join(f'{FORMS.get(p.get("form") or "", "piece")} — "{p.get("title", "")[:60]}"'
                              f' by {p.get("author") or "unknown"} ({p.get("source", "")}, {(p.get("published") or "")[:4] or "n.d."})'
                              for p in picks)
        else:
            items = "; ".join(
                f'{"wildcard" if p.get("wildcard") else CATEGORY_LABELS.get(p.get("category") or "", p.get("category") or "other")}'
                f' — "{p.get("title", "")[:70]}"' for p in picks)
        lines.append(f"- {day['date']}: {items}")
    return "\n".join(lines)


def pick_year(p: dict) -> int | None:
    stamp = p.get("published") or ""
    return int(stamp[:4]) if stamp[:4].isdigit() else None


def date_label(p: dict) -> str:
    """"1985" for an archive piece dated only by its issue, "March 2019" for an older one, "Nov 24" for a new one."""
    if not p.get("published"):
        return ""
    d = dt.datetime.fromisoformat(p["published"])
    if p.get("year_only"):
        return str(d.year)
    return d.strftime("%b %-d") if (now_utc() - d).days < 300 else d.strftime("%B %Y")


def literary_shelf(p: dict) -> str:
    """Which heading a Literary pick sits under. Decided here, not by the model."""
    if p.get("featured"):
        return "featured"
    if p.get("wildcard"):
        return "wildcard"
    if vintage(p):
        return "archives"  # old, or an undated piece pulled from a magazine's back issues
    return FORM_SHELF.get(p.get("form") or "", "essays")


def still_on_the_shelf(archive: list[dict], feedback: list[dict], library: dict, today: set[str]) -> list[dict]:
    """Earlier Literary picks the reader hasn't rated or saved yet. A good piece shouldn't
    vanish just because a new day started; it stays until it's dealt with or SHELF_DAYS pass."""
    done = {f["url"] for f in feedback} | set(library) | today
    cutoff = (today_et() - dt.timedelta(days=SHELF_DAYS)).strftime("%Y-%m-%d")
    out = []
    for day in archive:
        if day["date"] < cutoff:
            break
        for p in day["picks"]:
            if pick_section(p) == "literary" and p.get("form") and p["url"] not in done:
                done.add(p["url"])
                out.append({**p, "section": "literary", "earlier": day["date"]})
    return sorted(out, key=lambda p: (p["earlier"], p.get("score") or 0), reverse=True)[:SHELF_MAX]


# --------------------------------------------------------------------------- reading time

def add_reading_times(picks: list[dict], fetch=http_get) -> None:
    def estimate(p):
        words = p.get("words") or 0
        if words < 300:
            try:
                page = fetch(p["url"], timeout=12).decode("utf-8", "ignore")
                m = re.search(r"(?is)<article.*?</article>", page)
                words = max(words, word_count(strip_html(m.group(0) if m else page)))
            except Exception:
                pass
        gated = p.get("access") in ("limited", "library", "paid")  # a teaser isn't the piece
        p["minutes"] = max(1, round(words / WORDS_PER_MINUTE)) if words >= (900 if gated else 150) else None

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(estimate, picks))


# --------------------------------------------------------------------------- render

CATEGORY_LABELS = {
    "hardware": "Hardware", "systems": "Systems", "ai-ml": "AI / ML", "robotics": "Robotics & RL", "math-physics": "Math & Physics",
    "explainers": "Explainer", "science-essays": "Science", "essays": "Essay", "literary": "Literary",
    "fiction": "Fiction", "history": "History", "wildcard": "Curiosities",
    "books": "Books & Criticism", "philosophy": "Philosophy", "linguistics": "Language",
    "poetry": "Poetry", "reportage": "Reportage", "art": "Art", "music": "Music", "film": "Film",
}


def render(picks: list[dict], method: str, window_hours: int, n_candidates: int, out_dir: Path,
           library: dict | None = None, archive: list[dict] | None = None, shelf: list[dict] | None = None) -> Path:
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=select_autoescape(["html", "j2"]))
    env.filters["host"] = lambda u: urllib.parse.urlparse(u).netloc.removeprefix("www.")
    env.filters["catlabel"] = lambda c: CATEGORY_LABELS.get(c or "", (c or "Reading").replace("-", " ").title())
    picks = page_order(picks)
    env.filters["by_section"] = lambda ps: [(sec["label"], [p for p in ps if pick_section(p) == key])
                                            for key, sec in SECTIONS.items()]
    env.filters["formlabel"] = lambda p: (FORMS.get(p.get("form") or "") or
                                          CATEGORY_LABELS.get(p.get("category") or "", "Reading"))
    env.filters["datelabel"] = date_label
    env.filters["shortdate"] = lambda d: dt.date.fromisoformat(d).strftime("%b %-d")
    shelf = list(shelf or [])
    for i, p in enumerate(picks + shelf):
        p["idx"] = i  # position in the page's PICKS array, whichever tab the pick is on
        p["access_label"] = ACCESS.get(p.get("access") or "", "")
    tabs = []
    for key, sec in SECTIONS.items():
        mine = [p for p in picks if pick_section(p) == key]
        tab = {"key": key, "label": sec["label"], "wild_note": sec["wild_note"], "count": len(mine),
               "minutes": sum(p.get("minutes") or 0 for p in mine)}
        if key == "literary":
            by_shelf = {k: [p for p in mine if literary_shelf(p) == k] for k, _ in SHELVES}
            tab.update(literary=True, shelf=shelf,
                       shelves=[{"key": k, "label": label, "picks": by_shelf[k]} for k, label in SHELVES if by_shelf[k]])
        else:
            tab.update(core=[p for p in mine if not p.get("wildcard")], wild=[p for p in mine if p.get("wildcard")])
        tabs.append(tab)
    env.filters["humandate"] = lambda d: dt.date.fromisoformat(d).strftime("%A, %B %-d, %Y")
    today = today_et()
    repo = os.environ.get("GITHUB_REPOSITORY") or os.environ.get("DIGEST_REPO", "")
    library_items = sorted((library or {}).values(), key=lambda i: i["added"], reverse=True)
    common = dict(
        date_iso=today.strftime("%Y-%m-%d"),
        repo=repo,
        issue_prefix=FEEDBACK_ISSUE_PREFIX,
        library_js={i["url"]: i["list"] for i in library_items},
        library_items=library_items,
        category_labels=CATEGORY_LABELS,
    )
    page = env.get_template("index.html.j2").render(
        **common,
        picks=picks,
        tabs=tabs,
        picks_js=[{k: p.get(k) for k in ("url", "title", "source", "wildcard", "category", "why_it_matters")}
                  for p in picks + shelf],
        date_human=today.strftime("%A, %B %-d, %Y"),
        date_short=today.strftime("%b %-d"),
        greeting="Good morning",  # it's a morning paper, whenever GitHub gets around to printing it
        method=method,
        window_hours=window_hours,
        n_candidates=n_candidates,
        total_minutes=sum(p.get("minutes") or 0 for p in picks),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "index.html"
    out.write_text(page)
    (out_dir / "library.html").write_text(env.get_template("library.html.j2").render(**common))
    (out_dir / "archive.html").write_text(env.get_template("archive.html.j2").render(**common, days=archive or []))
    (out_dir / ".nojekyll").write_text("")
    return out


# --------------------------------------------------------------------------- mock mode

# (title, excerpt, words, author, reason to read — None marks junk the editor should pass over)
MOCK_SAMPLES = {
    "stem": [
        ("Why HBM bandwidth, not FLOPs, bounds LLM inference", "A deep look at memory-bound decode on modern accelerators.", 2400, "Sam Rivera",
         "Shows, with real roofline numbers, why decode speed tracks memory bandwidth, and what that means for the next accelerator generation."),
        ("Startup X raises $40M for AI-native spreadsheets", "The company announced its Series B today.", 300, "", None),
        ("The strange arithmetic of sphere packing in high dimensions", "Mathematicians found a new lower bound.", 3100, "Lena Okafor",
         "A new lower bound in high dimensions, explained through a surprisingly simple random construction."),
        ("What induction heads tell us about in-context learning", "Circuits, revisited.", 3600, "Priya Natarajan",
         "Revisits the circuit behind in-context learning and finds it does more than copying."),
        ("10 AI tools you need this week", "Our roundup of the hottest launches.", 600, "", None),
        ("Why legged robots still fall over", "Contact-rich control, and what sim-to-real leaves out.", 2800, "Jonas Weber",
         "Explains why contact, not perception, is the hard part of legged locomotion, with failure cases from real hardware."),
        ("How concrete got cheap", "The industrial history of cement kilns.", 2900, "",
         "How kiln engineering, not chemistry, made cement cheap, and why that matters for housing today."),
    ],
    "literary": [
        ("On Self-Reliance, again", "An essay on attention and solitude in the age of feeds.", 4200, "Thomas Hale",
         "A writer goes back to Emerson expecting to be embarrassed and is instead accused. The sentences have his impatience, and the argument turns on a walk that doesn't go as planned."),
        ("The forgotten cartographers of the Ottoman court", "A narrative history of mapmaking.", 5200, "Defne Arslan",
         "History told through one disputed coastline. It opens in a workshop where three men are arguing over where to put an island none of them has seen."),
        ("The 25 best books of the season", "Our editors' picks.", 500, "", None),
        ("Late style", "On the last novels of writers who stopped caring what readers thought.", 6100, "Edmund Vance",
         "A review that starts with a bad last novel and becomes an argument about what writers owe anyone. Unfair in places, and better for it."),
        ("The Lily-White Boys", "A story. They had been to a party, and it was snowing.", 3900, "Wilhelmina Marsh",
         "A couple walk home from a Christmas party in falling snow, and the story is in what they notice and decline to mention. Almost nothing is said outright."),
        ("Author announces spring tour dates", "Tickets go on sale Friday.", 200, "", None),
        ("Ghazal for the last ferry", "A poem. The harbour lights repeat the one word they know.", 180, "Naveed Rahimi",
         "Seven couplets that keep returning to the same harbour and the same word, each time meaning something slightly worse."),
        ("The art of fiction, in a kitchen", "An interview about revision, done while cooking.", 7400, "Ines Okonkwo",
         "A novelist is interviewed while making dinner and keeps answering questions about plot with remarks about onions. Her account of throwing away four hundred pages is the centre of it."),
        ("The organ that took 639 years to play one piece", "A church in Halberstadt and a very slow score.", 2200, "Peter Lindqvist",
         "A report from a church where a single chord has been sounding for years, and where people have bought tickets for a note change none of them will live to hear."),
    ],
}
MOCK_FORMS = {"On Self-Reliance, again": "essay", "The forgotten cartographers of the Ottoman court": "history",
              "Late style": "review", "The Lily-White Boys": "fiction", "Ghazal for the last ferry": "poetry",
              "The art of fiction, in a kitchen": "interview",
              "The organ that took 639 years to play one piece": "reportage"}
MOCK_REASONS = {title: why for samples in MOCK_SAMPLES.values() for title, _, _, _, why in samples}


def mock_fetcher(feed: dict) -> list[dict]:
    """Synthetic feed so the whole pipeline can run offline."""
    t = now_utc()
    offset = sum(map(ord, feed["name"]))  # stagger dates so every sample shows up somewhere
    rss = "".join(
        f"<item><title>{html.escape(title)}</title><author>{html.escape(author)}</author>"
        f"<link>https://{feed['url'].split('/')[2]}/posts/{i}</link>"
        f"<pubDate>{(t - dt.timedelta(hours=(i * 5 + offset) % 44 + 1)).strftime('%a, %d %b %Y %H:%M:%S +0000')}</pubDate>"
        f"<description>{html.escape(desc)}</description>"
        f"<content:encoded>{html.escape(('word ' * words))}</content:encoded></item>"
        for i, (title, desc, words, author, _) in enumerate(MOCK_SAMPLES[feed_section(feed)])
    )
    raw = (f'<?xml version="1.0"?><rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">'
           f"<channel><title>{html.escape(feed['name'])}</title>{rss}</channel></rss>").encode()
    items = parse_feed(feed, raw)
    if feed.get("type") == "archive":  # back issues: the same pieces, decades old
        for i in items:
            i.update(archive=True, year_only=True, published=year_iso(1960 + (offset + len(i["title"])) % 60),
                     url=i["url"].replace("/posts/", "/archive/"))
    return items


def mock_llm(system, user, schema=None) -> str:
    if schema is None:
        return "- Likes memory-hierarchy deep dives\n- Dislikes funding news"
    ids = [int(m) for m in re.findall(r'<candidate id="(\d+)">', user)]
    titles = dict(zip(ids, re.findall(r"title: (.*)", user)))
    if schema is SHORTLIST_SCHEMA:  # the first and last copy of each sample title, plus a bad id that must be dropped
        by_title: dict[str, list[int]] = {}
        for i in ids:
            by_title.setdefault(titles[i], []).append(i)
        keep = [i for group in by_title.values() for i in dict.fromkeys((group[0], group[-1]))]
        return json.dumps({"ids": keep + [99999]})
    literary = schema is LITERARY_SCHEMA
    picks, used = [], set()
    for title, why in MOCK_REASONS.items():  # sample order: the last good one is the wildcard
        mine = [i for i in ids if titles[i] == html.unescape(title)]
        # the mock literary editor takes every other piece from the back issues (listed last)
        i = (mine[-1] if literary and len(picks) % 2 else mine[0]) if mine else None
        if why and i is not None and title not in used and len(picks) < (LITERARY_N if literary else TOP_N):
            used.add(title)
            picks.append({"id": i, "score": 9 - len(picks) // 2, "why_it_matters": why, "wildcard": False,
                          **({"form": MOCK_FORMS.get(title, "essay"), "featured": not picks} if literary else {})})
    if picks:
        picks[-1]["wildcard"] = True
    picks.append({"id": 99999, "score": 10, "why_it_matters": "hallucinated id, must be dropped", "wildcard": False,
                  **({"form": "essay", "featured": False} if literary else {})})
    return json.dumps({"picks": picks})


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="offline run with synthetic feeds and a fake LLM")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM and use the chronological fallback")
    ap.add_argument("--dry-run", action="store_true", help="don't write state/ or touch GitHub issues")
    ap.add_argument("--out", default="public", help="output directory (default: public)")
    ap.add_argument("--check-feeds", action="store_true", help="only report which sources can be fetched")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.check_feeds:
        return check_feeds(load_feeds())
    dry = args.dry_run or args.mock
    feeds = load_feeds()
    seen: dict = {} if args.mock else read_json(SEEN_PATH, {})
    meta: dict = read_json(META_PATH, {})
    taste = (ROOT / "taste.md").read_text()
    PAGE_CACHE.update(read_json(PAGES_PATH, {}))

    feedback = read_feedback()
    library: dict = read_json(LIBRARY_PATH, {})
    if not dry:
        new_votes, library_ops = ingest_feedback_issues()
        if library_ops:
            STATE.mkdir(exist_ok=True)
            apply_library_ops(library, library_ops)
            LIBRARY_PATH.write_text(json.dumps(library, indent=1, sort_keys=True) + "\n")
        if new_votes:
            STATE.mkdir(exist_ok=True)
            with FEEDBACK_PATH.open("a") as fh:
                for v in new_votes:
                    fh.write(json.dumps(v) + "\n")
            feedback = latest_vote_per_article(feedback + new_votes)

    if args.no_llm:
        use_llm, llm = False, call_llm
    elif args.mock:
        use_llm, llm = True, mock_llm
    else:
        use_llm, llm = has_api_key(), call_llm
    log.info("ranking with: %s", ANTHROPIC_MODEL if use_llm else "none (chronological fallback)")

    if not dry:
        STATE.mkdir(exist_ok=True)
        maybe_update_learned_taste(use_llm, taste, feedback, meta, llm=llm)
    learned = LEARNED_PATH.read_text() if LEARNED_PATH.exists() else ""
    if "Nothing learned yet" in learned:
        learned = ""

    today = today_et().strftime("%Y-%m-%d")
    archive = [] if args.mock else [d for d in load_archive() if d["date"] != today]

    def mock_read(cands):
        for c in cands:
            c["text"] = c["summary"]

    brief_path = ROOT / "literary.md"
    briefs = {"literary": brief_path.read_text() if brief_path.exists() else ""}
    shown = {p["url"]: d["date"] for d in archive for p in d["picks"]}  # never recommend a piece twice
    picks, methods, n_candidates, window = [], [], 0, LOOKBACK_HOURS
    for key in SECTIONS:  # each tab is gathered and ranked on its own
        mine = [f for f in feeds if f["section"] == key]
        fetcher = mock_fetcher if args.mock else fetch_feed
        if key == "literary":
            candidates = gather_literary(mine, {**shown, **seen}, fetcher=fetcher)
        else:
            candidates, window = gather_candidates(mine, seen, fetcher=fetcher)
        chosen, how = rank(candidates, briefs.get(key, taste), "" if key in briefs else learned, feedback, use_llm,
                           llm=llm, library=library, recent=format_recent_picks(archive, key, 7 if key in briefs else 4),
                           section=key, read_text=mock_read if args.mock else fetch_full_text)
        for p in chosen:
            p["section"] = key
        log.info("%s: %d picks from %d candidates (%s)", key, len(chosen), len(candidates), how)
        picks += chosen
        n_candidates += len(candidates)
        methods.append(f"{SECTIONS[key]['label']}: {how[0].lower() + how[1:]}")
    method = ". ".join(methods)
    if args.mock:
        for p in picks:
            p["minutes"] = max(1, round((p.get("words") or 0) / WORDS_PER_MINUTE)) or None
    else:
        add_reading_times(picks)

    entry = archive_entry(picks, method, n_candidates)
    out = render(picks, method, window, n_candidates, ROOT / args.out, library=library,
                 archive=[entry] + archive,
                 shelf=still_on_the_shelf(archive, feedback, library, {p["url"] for p in picks}))
    log.info("wrote %s (%d picks; %s)", out, len(picks), method)

    if not dry:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        (ARCHIVE_DIR / f"{entry['date']}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n")
        today = now_utc().strftime("%Y-%m-%d")
        for p in picks:
            seen[p["url"]] = today
        cutoff = (now_utc() - dt.timedelta(days=SEEN_RETENTION_DAYS)).strftime("%Y-%m-%d")
        seen = {u: d for u, d in seen.items() if d >= cutoff}
        SEEN_PATH.write_text(json.dumps(seen, indent=1, sort_keys=True) + "\n")
        PAGES_PATH.write_text(json.dumps(PAGE_CACHE, indent=1, sort_keys=True) + "\n")
        meta["last_built"] = today_et().strftime("%Y-%m-%d")
        META_PATH.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
