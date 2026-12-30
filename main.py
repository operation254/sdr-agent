import asyncio
import csv
import io
import json
import os
import random
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse

import dns.resolver
import httpx
import phonenumbers
from bs4 import BeautifulSoup
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

# --- Configuration ---
API_KEY = os.getenv("SDR_API_KEY", "change-me-in-production")
UI_DEFAULT_API_KEY = os.getenv("UI_DEFAULT_API_KEY", API_KEY if API_KEY != "change-me-in-production" else "")

DB_PATH = os.getenv("SDR_DB_PATH", "sdr_cache.db")
CACHE_TTL_HOURS = int(os.getenv("SDR_CACHE_TTL_HOURS", "72"))

STAGE_BATCH_SIZE = int(os.getenv("STAGE_BATCH_SIZE", "30"))
STAGE1_CONCURRENCY = int(os.getenv("STAGE1_CONCURRENCY", "4"))
STAGE2_CONCURRENCY = int(os.getenv("STAGE2_CONCURRENCY", "6"))
SEARCH_MIN_DELAY_SEC = float(os.getenv("SEARCH_MIN_DELAY_SEC", "1.0"))
SEARCH_MAX_DELAY_SEC = float(os.getenv("SEARCH_MAX_DELAY_SEC", "2.2"))

DEFAULT_AI_PROVIDER = os.getenv("DEFAULT_AI_PROVIDER", "").strip().lower()
DEFAULT_AI_API_KEY = os.getenv("DEFAULT_AI_API_KEY", "").strip()
DEFAULT_AI_MODEL = os.getenv("DEFAULT_AI_MODEL", "").strip()

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2026-10-21"

DEFAULT_MODELS = {
    "gemini": "gemini-2.0-flash",
    "claude": "claude-sonnet-4-6",
    "openai": "gpt-4o-mini",
}

CANDIDATE_PATHS = [
    "",
    "/contact",
    "/contact-us",
    "/pages/contact",
    "/pages/contact-us",
    "/pages/visit",
    "/pages/book-an-appointment",
    "/about",
    "/about-us",
    "/pages/about",
    "/service/about",
    "/services",
    "/policies/contact-information",
    "/policies/privacy-policy",
]

PAGE_KEYWORDS = ("contact", "about", "team", "visit", "location", "appointment", "book", "policy", "privacy")

FREEMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "icloud.com", "me.com", "mac.com", "live.com", "msn.com",
}

SKIP_DOMAINS = (
    "duckduckgo.com", "google.com", "bing.com", "yahoo.com",
    "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "yelp.com", "yellowpages.com", "mapquest.com", "bbb.org", "manta.com",
    "zoominfo.com", "apollo.io", "dnb.com", "bloomberg.com", "faire.com",
    "pinterest.com", "tiktok.com", "youtube.com", "etsy.com",
    "domainmarket.com", "sedo.com", "hugedomains.com", "dan.com", "afternic.com",
    "godaddy.com", "wix.com", "squarespace.com", "shopify.com",
)

BLOCKED_EMAIL_EXACT = {"example@example.com", "user@domain.com", "filler@godaddy.com", "interested@domainmarket.com"}
BLOCKED_EMAIL_DOMAINS = ("sentry.io", "wixpress.com", "example.com", "example.org")
HARD_BLOCK_PREFIXES = ("noreply@", "no-reply@", "donotreply@", "mailer-daemon@")
COMPLIANCE_PREFIXES = ("dpo@", "privacy@", "complaints@", "abuse@", "legal@", "security@")
PRIORITY_ROLE_PREFIXES = ("sales@", "hello@", "info@", "contact@", "growth@", "partnerships@", "bizdev@", "support@")
OTHER_ROLE_PREFIXES = ("admin@", "team@", "careers@", "press@", "billing@", "accounting@")
ASSET_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js", ".pdf")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

STRICT_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
OBFUSCATED_EMAIL_REGEX = re.compile(
    r"([a-zA-Z0-9._%+-]+)\s*(?:[at]|\(at\)|\s+at\s+)\s*([a-zA-Z0-9.-]+)\s*(?:[dot]|\(dot\)|\s+dot\s+)\s*([a-zA-Z]{2,})",
    re.IGNORECASE,
)


# --- Schemas ---
class SDRProviderAccount(BaseModel):
    sdr_name: str = ""
    provider: Literal["gemini", "claude", "openai", "none"] = "none"
    api_key: str = ""
    model: str = ""


class LeadInput(BaseModel):
    company_name: str
    first_name: str = ""
    last_name: str = ""
    city: str = ""
    state: str = ""
    store_type: str = ""
    website: str = ""
    search_hint: str = ""
    faire_email: str = ""
    faire_email_status: str = ""
    seed_emails: list[str] = Field(default_factory=list)


class CandidateDraft(BaseModel):
    website: str = ""
    candidate_urls: list[str] = Field(default_factory=list)
    candidate_emails: list[str] = Field(default_factory=list)
    candidate_phones: list[str] = Field(default_factory=list)
    instagram: str | None = None
    facebook: str | None = None
    linkedin: str | None = None
    x_twitter: str | None = None
    candidate_source: str = "search_draft"
    ai_note: str = ""


class ContactOut(BaseModel):
    value: str
    contact_type: Literal["email", "phone"]
    category: Literal["decision_maker", "role_based", "compliance", "general"]
    source_url: str
    confidence: Literal["high", "medium", "low"]
    verified: bool = True


class SocialsOut(BaseModel):
    google: str | None = None
    linkedin: str | None = None
    instagram: str | None = None
    facebook: str | None = None
    x_twitter: str | None = None


class CompanyResult(BaseModel):
    company_name: str
    domain: str
    site_live: bool = False
    mx_verified: bool = False
    status: Literal["verified_live", "partial", "not_found"]
    stage_resolved: Literal[
        "website_http",
        "website_js",
        "ai_validated",
        "search_fallback",
        "input_seed",
        "unresolved",
    ]
    contacts: list[ContactOut]
    socials: SocialsOut
    cached: bool = False
    checked_at: str


class RunStageRequest(BaseModel):
    job_id: str
    max_batches: int = Field(default=1, ge=1, le=50)
    batch_size: int | None = Field(default=None, ge=1, le=50)
    account_override: SDRProviderAccount | None = None


# --- Rate Pacer & Browser Manager ---
class SearchPacer:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._last_ts = 0.0
        self._backoff = 0.0

    async def wait_turn(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = random.uniform(SEARCH_MIN_DELAY_SEC, SEARCH_MAX_DELAY_SEC) + self._backoff
            if now - self._last_ts < wait:
                await asyncio.sleep(wait - (now - self._last_ts))
            self._last_ts = time.monotonic()

    async def throttle(self) -> None:
        async with self._lock:
            self._backoff = min(12.0, self._backoff * 2.0 + 1.5)

    async def reset(self) -> None:
        async with self._lock:
            self._backoff = 0.0


search_pacer = SearchPacer()


class BrowserManager:
    def __init__(self) -> None:
        self._pw: Any = None
        self._browser: Any = None
        self._sem = asyncio.Semaphore(2)

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright

            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(
                headless=True,
                args=["--disable-blink-features=AutomationControlled"],
            )
        except Exception:
            self._pw = None
            self._browser = None

    async def stop(self) -> None:
        for obj in (self._browser, self._pw):
            if obj:
                try:
                    await obj.close()
                except Exception:
                    pass

    async def render_html(self, url: str) -> str | None:
        if not self._browser:
            return None
        async with self._sem:
            ctx = None
            try:
                ctx = await self._browser.new_context(
                    user_agent=HEADERS["User-Agent"],
                    viewport={"width": 1366, "height": 768},
                    locale="en-US",
                )
                page = await ctx.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=10000)
                await page.wait_for_timeout(700)
                return await page.content()
            except Exception:
                return None
            finally:
                if ctx:
                    try:
                        await ctx.close()
                    except Exception:
                        pass


browser_mgr = BrowserManager()


# --- SQLite Storage ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS domain_cache (
                domain TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS staged_jobs (
                job_id TEXT PRIMARY KEY,
                batch_size INTEGER NOT NULL,
                account_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS staged_leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                stage1_done INTEGER NOT NULL DEFAULT 0,
                stage2_done INTEGER NOT NULL DEFAULT 0,
                lead_json TEXT NOT NULL,
                draft_json TEXT,
                result_json TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )


def get_cached(domain: str) -> dict | None:
    try:
        with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
            row = conn.execute(
                "SELECT payload, updated_at FROM domain_cache WHERE domain = ?", (domain,)
            ).fetchone()
        if not row:
            return None
        age_hours = (datetime.now(timezone.utc) - datetime.fromisoformat(row[1])).total_seconds() / 3600
        if age_hours > CACHE_TTL_HOURS:
            return None
        data = json.loads(row[0])
        if "site_live" not in data or "mx_verified" not in data:
            return None
        return data
    except Exception:
        return None


def set_cached(domain: str, payload: dict) -> None:
    try:
        clean = dict(payload)
        clean["contacts"] = [c for c in payload.get("contacts", []) if c.get("source_url") != "input_sheet"]
        with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO domain_cache (domain, payload, updated_at) VALUES (?, ?, ?)",
                (domain, json.dumps(clean), datetime.now(timezone.utc).isoformat()),
            )
    except Exception:
        pass


# --- Helpers & Validators ---
def is_masked(val: str) -> bool:
    return "•" in val or "*" in val


def is_blocked_host(host: str) -> bool:
    h = host.lower().removeprefix("www.")
    return any(h == d or h.endswith(f".{d}") for d in SKIP_DOMAINS)


def normalize_email(raw: str) -> str:
    cleaned = unquote(raw or "").strip().lower()
    if cleaned.startswith("mailto:"):
        cleaned = cleaned.removeprefix("mailto:").split("?")[0].strip()
    cleaned = cleaned.strip(".,;:\"'()<>[]{}")
    if not cleaned or " " in cleaned or is_masked(cleaned) or not STRICT_EMAIL_RE.fullmatch(cleaned):
        return ""
    if cleaned in BLOCKED_EMAIL_EXACT or any(cleaned.startswith(p) for p in HARD_BLOCK_PREFIXES):
        return ""
    if cleaned.endswith(ASSET_EXTENSIONS):
        return ""
    _, _, dom = cleaned.partition("@")
    if any(dom == d or dom.endswith(f".{d}") for d in BLOCKED_EMAIL_DOMAINS):
        return ""
    return cleaned


def decode_cfemail(encoded: str) -> str:
    try:
        key = int(encoded[:2], 16)
        return "".join(chr(int(encoded[i : i + 2], 16) ^ key) for i in range(2, len(encoded), 2))
    except Exception:
        return ""


def normalize_domain(raw_url: str) -> tuple[str, str]:
    cleaned = (raw_url or "").strip()
    if not cleaned or " " in cleaned or is_masked(cleaned):
        return "", ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return "", ""
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if not host or "." not in host or is_blocked_host(host):
        return "", ""
    return host, f"https://{host}"


def normalize_http_url(raw_url: str, base_url: str = "") -> str:
    cleaned = (raw_url or "").strip()
    if not cleaned or is_masked(cleaned):
        return ""
    try:
        full = (
            urljoin(base_url, cleaned)
            if base_url
            else (cleaned if cleaned.startswith(("http://", "https://")) else f"https://{cleaned}")
        )
        parsed = urlparse(full)
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"


def root_domain(host: str) -> str:
    parts = host.lower().removeprefix("www.").split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def clean_search_name(company_name: str) -> str:
    raw = (company_name or "").strip()
    return raw.split("@", 1)[0].strip() if STRICT_EMAIL_RE.fullmatch(raw) else raw


def verify_mx_live(domain: str, mx_cache: dict[str, bool]) -> bool:
    dom = domain.lower().strip()
    if not dom:
        return False
    if dom in mx_cache:
        return mx_cache[dom]
    try:
        ok = len(dns.resolver.resolve(dom, "MX", lifetime=2.5)) > 0
    except Exception:
        ok = False
    mx_cache[dom] = ok
    return ok


def classify_email_live(
    email: str, company_domain: str, mx_cache: dict[str, bool]
) -> tuple[Literal["decision_maker", "role_based", "compliance", "general"], Literal["high", "medium", "low"], bool]:
    lower = email.lower()
    local_part, _, email_domain = lower.partition("@")
    mx_ok = verify_mx_live(email_domain, mx_cache)

    comp_root = root_domain(company_domain) if company_domain else ""
    em_root = root_domain(email_domain)
    domain_matches = bool(company_domain) and (
        email_domain == company_domain
        or (comp_root and em_root == comp_root)
        or (company_domain.split(".")[0] == email_domain.split(".")[0] and len(company_domain.split(".")[0]) >= 4)
    )

    if any(lower.startswith(p) for p in COMPLIANCE_PREFIXES):
        category: Literal["decision_maker", "role_based", "compliance", "general"] = "compliance"
    elif any(lower.startswith(p) for p in PRIORITY_ROLE_PREFIXES + OTHER_ROLE_PREFIXES):
        category = "role_based"
    elif "." in local_part and domain_matches:
        category = "decision_maker"
    else:
        category = "general"

    confidence: Literal["high", "medium", "low"] = "high" if (domain_matches and mx_ok) else ("medium" if mx_ok else "low")
    return category, confidence, mx_ok


def contact_sort_key(contact: ContactOut, company_domain: str) -> tuple[int, int, int, int]:
    val = contact.value.lower()
    comp_root = root_domain(company_domain) if company_domain else ""
    verified_rank = 0 if contact.verified else 1
    conf_rank = {"high": 0, "medium": 1, "low": 2}[contact.confidence]

    if contact.contact_type == "email":
        same_org = 0 if (comp_root and root_domain(val.partition("@")[-1]) == comp_root) else 1
        cat_rank = (
            0 if contact.category == "decision_maker"
            else 1 if any(val.startswith(p) for p in PRIORITY_ROLE_PREFIXES)
            else 2 if contact.category == "role_based"
            else 3 if contact.category == "general"
            else 5
        )
        return (verified_rank, same_org, cat_rank, conf_rank)
    return (verified_rank, 2, 4, conf_rank)


def extract_us_phones(text: str, soup: BeautifulSoup, source_url: str) -> list[ContactOut]:
    found: dict[str, ContactOut] = {}

    def _add(raw: str, conf: Literal["high", "medium", "low"]) -> None:
        if not raw or is_masked(raw):
            return
        for match in phonenumbers.PhoneNumberMatcher(raw, "US"):
            if phonenumbers.is_valid_number_for_region(match.number, "US"):
                fmt = phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.NATIONAL)
                if fmt not in found or conf == "high":
                    found[fmt] = ContactOut(
                        value=fmt, contact_type="phone", category="general",
                        source_url=source_url, confidence=conf, verified=True,
                    )

    for a in soup.select("a[href^='tel:']"):
        _add(unquote(a.get("href", "")).removeprefix("tel:").split("?")[0].strip(), "high")
    if text:
        _add(text, "medium")
    return list(found.values())


def assign_social_url(socials: SocialsOut, candidate_url: str) -> None:
    low = (candidate_url or "").lower().strip()
    clean = candidate_url.split("?")[0].rstrip("/")
    if not clean.startswith(("http://", "https://")) and any(
        s in low for s in ("instagram.com/", "facebook.com/", "linkedin.com/", "x.com/", "twitter.com/")
    ):
        clean = f"https://{clean.lstrip('/')}"
    if not clean.startswith(("http://", "https://")):
        return
    low_c = clean.lower()
    if ("linkedin.com/company/" in low_c or "linkedin.com/in/" in low_c) and not socials.linkedin:
        socials.linkedin = clean
    elif "instagram.com/" in low_c and not any(x in low_c for x in ("/p/", "/reel/", "/explore", "/accounts")) and not socials.instagram:
        socials.instagram = clean
    elif "facebook.com/" in low_c and not any(x in low_c for x in ("/sharer", "/share", "dialog/share", "/tr?")) and not socials.facebook:
        socials.facebook = clean
    elif ("twitter.com/" in low_c or "x.com/" in low_c) and not any(x in low_c for x in ("/intent/", "/share", "/home")) and not socials.x_twitter:
        socials.x_twitter = clean


def discover_subpage_urls(soup: BeautifulSoup, base_url: str, active_domain: str) -> list[str]:
    discovered: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        try:
            full = urljoin(base_url, a["href"]).split("#")[0].split("?")[0].strip()
            parsed = urlparse(full)
        except ValueError:
            continue
        host = (parsed.hostname or "").lower().removeprefix("www.")
        hay = f"{parsed.path.lower()} {a.get_text(' ', strip=True).lower()}"
        if host == active_domain and any(k in hay for k in PAGE_KEYWORDS) and full not in seen:
            seen.add(full)
            discovered.append(full)
    return discovered[:8]


def extract_json_ld(
    soup: BeautifulSoup, source_url: str, company_domain: str, mx_cache: dict[str, bool]
) -> tuple[list[ContactOut], SocialsOut]:
    contacts: list[ContactOut] = []
    socials = SocialsOut()
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if isinstance(node.get("@graph"), list):
                    stack.extend(node["@graph"])
                if isinstance(node.get("email"), str):
                    em = normalize_email(node["email"])
                    if em:
                        cat, conf, ver = classify_email_live(em, company_domain, mx_cache)
                        contacts.append(ContactOut(value=em, contact_type="email", category=cat, source_url=source_url, confidence=conf, verified=ver))
                if isinstance(node.get("telephone"), str):
                    for m in phonenumbers.PhoneNumberMatcher(node["telephone"], "US"):
                        if phonenumbers.is_valid_number_for_region(m.number, "US"):
                            contacts.append(ContactOut(value=phonenumbers.format_number(m.number, phonenumbers.PhoneNumberFormat.NATIONAL), contact_type="phone", category="general", source_url=source_url, confidence="high", verified=True))
                same_as = node.get("sameAs")
                if isinstance(same_as, str):
                    assign_social_url(socials, same_as)
                elif isinstance(same_as, list):
                    for s in same_as:
                        if isinstance(s, str):
                            assign_social_url(socials, s)
                for v in node.values():
                    if isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(node, list):
                stack.extend(node)
    return contacts, socials


def parse_html_page(
    html: str,
    page_url: str,
    company_domain: str,
    contacts_map: dict[str, ContactOut],
    merged_socials: SocialsOut,
    mx_cache: dict[str, bool],
) -> tuple[list[str], str]:
    soup = BeautifulSoup(html, "lxml")
    extra_urls = discover_subpage_urls(soup, page_url, company_domain)

    ld_contacts, ld_socials = extract_json_ld(soup, page_url, company_domain, mx_cache)
    for c in ld_contacts:
        contacts_map.setdefault(c.value, c)
    for attr in ("linkedin", "instagram", "facebook", "x_twitter"):
        setattr(merged_socials, attr, getattr(merged_socials, attr) or getattr(ld_socials, attr))

    for a in soup.find_all("a", href=True):
        try:
            assign_social_url(merged_socials, urljoin(page_url, a["href"]).strip())
        except ValueError:
            continue

    raw_emails: list[str] = []
    for cf in soup.select("[data-cfemail]"):
        dec = decode_cfemail(cf.get("data-cfemail", ""))
        if dec:
            raw_emails.append(dec)
    for a in soup.select("a[href*='/cdn-cgi/l/email-protection#']"):
        dec = decode_cfemail(a.get("href", "").split("#")[-1])
        if dec:
            raw_emails.append(dec)
    for a in soup.select("a[href^='mailto:']"):
        raw_emails.append(a.get("href", ""))

    script_texts: list[str] = []
    for sc in soup.find_all("script"):
        sc_txt = sc.string or sc.get_text() or ""
        if sc_txt:
            script_texts.append(sc_txt)
            if "@" in sc_txt or "\\u0040" in sc_txt:
                raw_emails.extend(EMAIL_REGEX.findall(sc_txt.replace("\\u0040", "@")))

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    visible_text = soup.get_text(" ", strip=True).replace("\\u0040", "@").replace("&#64;", "@")
    raw_emails.extend(EMAIL_REGEX.findall(visible_text))
    for user, host_part, tld in OBFUSCATED_EMAIL_REGEX.findall(visible_text):
        raw_emails.append(f"{user}@{host_part}.{tld}")

    for raw_em in raw_emails:
        clean_em = normalize_email(raw_em)
        if clean_em and clean_em not in contacts_map:
            cat, conf, ver = classify_email_live(clean_em, company_domain, mx_cache)
            contacts_map[clean_em] = ContactOut(
                value=clean_em, contact_type="email", category=cat,
                source_url=page_url, confidence=conf, verified=ver,
            )

    for phone in extract_us_phones(visible_text, soup, page_url):
        contacts_map.setdefault(phone.value, phone)

    return extra_urls, f"{visible_text.lower()} {' '.join(script_texts).lower()}"


async def fetch_html(client: httpx.AsyncClient, url: str) -> tuple[str | None, str, bool]:
    for attempt in range(2):
        try:
            resp = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=7.0)
            final_url = str(resp.url)
            is_live = resp.status_code < 400
            if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", "").lower():
                return resp.text, final_url, is_live
            if resp.status_code in (429, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(0.4)
                continue
            return None, final_url, is_live
        except Exception:
            if attempt == 0:
                await asyncio.sleep(0.4)
                continue
            return None, url, False
    return None, url, False


def unwrap_ddg_href(raw_href: str) -> str:
    if "uddg=" in raw_href:
        try:
            uddg = parse_qs(urlparse(raw_href).query).get("uddg", [])
            if uddg:
                return unquote(uddg[0])
        except ValueError:
            pass
    return raw_href


async def search_web_snippets(client: httpx.AsyncClient, query: str) -> list[dict[str, str]]:
    await search_pacer.wait_turn()
    for endpoint in (
        f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
        f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}",
    ):
        try:
            resp = await client.get(endpoint, headers=HEADERS, follow_redirects=True, timeout=7.0)
            low = resp.text.lower()
            if resp.status_code in (202, 429, 503) or "anomaly-modal" in low or "bots use duckduckgo" in low:
                await search_pacer.throttle()
                await asyncio.sleep(random.uniform(1.5, 2.8))
                continue
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "lxml")
                items: list[dict[str, str]] = []
                for res in soup.select(".result"):
                    a = res.select_one("a.result__a") or res.find("a", href=True)
                    snip = res.select_one(".result__snippet")
                    u = unwrap_ddg_href(a["href"]) if a and a.get("href") else ""
                    if u:
                        items.append({
                            "url": u,
                            "title": a.get_text(" ", strip=True) if a else "",
                            "snippet": snip.get_text(" ", strip=True) if snip else "",
                        })
                if not items:
                    for a in soup.select("a.result-link"):
                        u = unwrap_ddg_href(a.get("href", ""))
                        if u and u.startswith("http"):
                            items.append({"url": u, "title": a.get_text(" ", strip=True), "snippet": ""})
                if items:
                    await search_pacer.reset()
                    return items
        except Exception:
            await search_pacer.throttle()
    return []


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None
        return None


def _resolve_account(account: SDRProviderAccount) -> SDRProviderAccount:
    provider = account.provider
    api_key = account.api_key.strip()
    model = account.model.strip()
    if provider == "none" and DEFAULT_AI_PROVIDER in ("gemini", "claude", "openai") and DEFAULT_AI_API_KEY:
        provider = DEFAULT_AI_PROVIDER  # type: ignore[assignment]
        api_key = api_key or DEFAULT_AI_API_KEY
        model = model or DEFAULT_AI_MODEL
    if provider in ("gemini", "claude", "openai") and not model:
        model = DEFAULT_MODELS[provider]
    return SDRProviderAccount(sdr_name=account.sdr_name, provider=provider, api_key=api_key, model=model)


async def call_sdr_ai_connector(
    client: httpx.AsyncClient, account: SDRProviderAccount, lead: LeadInput
) -> tuple[dict[str, Any] | None, str, str]:
    acct = _resolve_account(account)
    if acct.provider == "none" or not acct.api_key:
        return None, "search_draft", ""

    payload_obj = {
        "company_name": lead.company_name,
        "city": lead.city,
        "state": lead.state,
        "store_type": lead.store_type,
        "existing_website": lead.website,
        "existing_faire_email": lead.faire_email,
    }
    system_prompt = (
        "You help SDRs find public candidate websites, contact/appointment/about URLs, emails, phones, "
        "and social links for a business. Return ONLY a JSON object with keys: "
        "website, candidate_urls (array of strings), candidate_emails (array of strings), "
        "candidate_phones (array of strings), instagram, facebook, linkedin, x_twitter. "
        "Leave unknown fields empty/null rather than inventing ungrounded details."
    )
    user_prompt = json.dumps(payload_obj)

    try:
        if acct.provider == "gemini":
            resp = await client.post(
                f"{GEMINI_OPENAI_BASE_URL}chat/completions",
                headers={"Authorization": f"Bearer {acct.api_key}", "Content-Type": "application/json"},
                json={
                    "model": acct.model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                return _parse_json_object(resp.json()["choices"][0]["message"]["content"]), f"gemini:{acct.model}", ""

            native_resp = await client.post(
                f"{GEMINI_NATIVE_BASE_URL}/{quote_plus(acct.model)}:generateContent?key={quote_plus(acct.api_key)}",
                headers={"Content-Type": "application/json"},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=12.0,
            )
            if native_resp.status_code == 200:
                parts = native_resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text_out = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
                return _parse_json_object(text_out), f"gemini:{acct.model}", ""

            return None, "gemini:error", f"Gemini HTTP {native_resp.status_code} for model '{acct.model}'."

        if acct.provider == "openai":
            resp = await client.post(
                OPENAI_CHAT_COMPLETIONS_URL,
                headers={"Authorization": f"Bearer {acct.api_key}", "Content-Type": "application/json"},
                json={
                    "model": acct.model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                return _parse_json_object(resp.json()["choices"][0]["message"]["content"]), f"openai:{acct.model}", ""
            return None, "openai:error", f"OpenAI HTTP {resp.status_code} for model '{acct.model}'."

        if acct.provider == "claude":
            resp = await client.post(
                ANTHROPIC_MESSAGES_URL,
                headers={
                    "x-api-key": acct.api_key,
                    "anthropic-version": ANTHROPIC_API_VERSION,
                    "Content-Type": "application/json",
                },
                json={
                    "model": acct.model,
                    "max_tokens": 500,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                blocks = resp.json().get("content", [])
                text_out = "\n".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
                return _parse_json_object(text_out), f"claude:{acct.model}", ""
            return None, "claude:error", f"Claude HTTP {resp.status_code} for model '{acct.model}'."
    except Exception as exc:
        return None, f"{acct.provider}:error", f"{acct.provider} error: {exc}"

    return None, f"{acct.provider}:fallback", ""


async def stage1_collect_candidate(
    client: httpx.AsyncClient, lead: LeadInput, account: SDRProviderAccount
) -> CandidateDraft:
    socials = SocialsOut()
    cand_urls: list[str] = []
    cand_emails: list[str] = []
    cand_phones: list[str] = []
    website_host = ""

    host, _ = normalize_domain(lead.website)
    if host:
        website_host = host
    assign_social_url(socials, lead.website)

    ai_data, source_tag, ai_note = await call_sdr_ai_connector(client, account, lead)
    if isinstance(ai_data, dict):
        ai_host, _ = normalize_domain(str(ai_data.get("website") or ""))
        if ai_host and not website_host:
            website_host = ai_host
        for u in ai_data.get("candidate_urls") or []:
            nu = normalize_http_url(str(u))
            if nu and nu not in cand_urls:
                cand_urls.append(nu)
        for em in ai_data.get("candidate_emails") or []:
            nem = normalize_email(str(em))
            if nem and nem not in cand_emails:
                cand_emails.append(nem)
        for ph in ai_data.get("candidate_phones") or []:
            for m in phonenumbers.PhoneNumberMatcher(str(ph), "US"):
                if phonenumbers.is_valid_number_for_region(m.number, "US"):
                    fmt = phonenumbers.format_number(m.number, phonenumbers.PhoneNumberFormat.NATIONAL)
                    if fmt not in cand_phones:
                        cand_phones.append(fmt)
        for attr in ("instagram", "facebook", "linkedin", "x_twitter"):
            if ai_data.get(attr):
                assign_social_url(socials, str(ai_data[attr]))

    clean_name = clean_search_name(lead.company_name)
    hint = lead.search_hint or " ".join(
        p for p in (lead.store_type if lead.store_type.lower() != "unknown store" else "", lead.city, lead.state) if p
    )
    if clean_name:
        items = await search_web_snippets(client, f'"{clean_name}" {hint}'.strip())
        empty_soup = BeautifulSoup("", "lxml")
        for it in items:
            nu = normalize_http_url(it.get("url", ""))
            if nu:
                assign_social_url(socials, nu)
                h, _ = normalize_domain(nu)
                if h:
                    if not website_host:
                        website_host = h
                    if nu not in cand_urls and len(cand_urls) < 5:
                        cand_urls.append(nu)
            blob = f"{it.get('title', '')} {it.get('snippet', '')}"
            for em in EMAIL_REGEX.findall(blob):
                nem = normalize_email(em)
                if nem and nem not in cand_emails:
                    cand_emails.append(nem)
            for ph_obj in extract_us_phones(blob, empty_soup, nu or "search_snippet"):
                if ph_obj.value not in cand_phones:
                    cand_phones.append(ph_obj.value)

    return CandidateDraft(
        website=website_host,
        candidate_urls=cand_urls[:5],
        candidate_emails=cand_emails[:8],
        candidate_phones=cand_phones[:8],
        instagram=socials.instagram,
        facebook=socials.facebook,
        linkedin=socials.linkedin,
        x_twitter=socials.x_twitter,
        candidate_source=source_tag,
        ai_note=ai_note,
    )


async def stage2_validate_lead(
    client: httpx.AsyncClient,
    lead: LeadInput,
    draft: CandidateDraft,
    mx_cache: dict[str, bool],
    use_cache: bool = True,
) -> CompanyResult:
    active_domain, base_url = normalize_domain(draft.website or lead.website)
    merged_socials = SocialsOut(
        linkedin=draft.linkedin,
        instagram=draft.instagram,
        facebook=draft.facebook,
        x_twitter=draft.x_twitter,
    )
    assign_social_url(merged_socials, lead.website)

    contacts_map: dict[str, ContactOut] = {}
    corpus_parts: list[str] = []
    site_live = False
    stage_resolved: Literal[
        "website_http",
        "website_js",
        "ai_validated",
        "search_fallback",
        "input_seed",
        "unresolved",
    ] = "unresolved"

    for raw_seed in lead.seed_emails:
        clean_seed = normalize_email(raw_seed)
        if clean_seed:
            cat, conf, ver = classify_email_live(clean_seed, active_domain, mx_cache)
            contacts_map[clean_seed] = ContactOut(
                value=clean_seed, contact_type="email", category=cat,
                source_url="input_sheet", confidence=conf, verified=ver,
            )
    if contacts_map:
        stage_resolved = "input_seed"

    if not active_domain and not use_cache:
        clean_name = clean_search_name(lead.company_name)
        hint = lead.search_hint or " ".join(
            p for p in (lead.store_type if lead.store_type.lower() != "unknown store" else "", lead.city, lead.state) if p
        )
        if clean_name:
            items = await search_web_snippets(client, f'"{clean_name}" {hint} contact OR phone OR email'.strip())
            empty_soup = BeautifulSoup("", "lxml")
            for it in items:
                nu = normalize_http_url(it.get("url", ""))
                if nu:
                    assign_social_url(merged_socials, nu)
                    h, b = normalize_domain(nu)
                    if h and not active_domain:
                        active_domain, base_url = h, b
                blob = f"{it.get('title', '')} {it.get('snippet', '')}"
                corpus_parts.append(blob.lower())
                for em in EMAIL_REGEX.findall(blob):
                    nem = normalize_email(em)
                    if nem and nem not in contacts_map:
                        cat, _, ver = classify_email_live(nem, active_domain, mx_cache)
                        if ver:
                            contacts_map[nem] = ContactOut(
                                value=nem, contact_type="email", category=cat,
                                source_url=nu or "search_fallback", confidence="medium", verified=True,
                            )
                            if stage_resolved in ("unresolved", "input_seed"):
                                stage_resolved = "search_fallback"
                for ph_obj in extract_us_phones(blob, empty_soup, nu or "search_fallback"):
                    ph_obj.confidence = "low"
                    if ph_obj.value not in contacts_map:
                        contacts_map[ph_obj.value] = ph_obj
                        if stage_resolved in ("unresolved", "input_seed"):
                            stage_resolved = "search_fallback"

    used_cache = False
    if use_cache and active_domain:
        cached = get_cached(active_domain)
        if cached:
            used_cache = True
            site_live = bool(cached.get("site_live", False))
            merged_socials = SocialsOut(**cached.get("socials", {}))
            if cached.get("stage_resolved") in ("website_http", "website_js", "ai_validated", "search_fallback"):
                stage_resolved = cached["stage_resolved"]
            for c_dict in cached.get("contacts", []):
                c_obj = ContactOut(**c_dict)
                if c_obj.value not in contacts_map:
                    contacts_map[c_obj.value] = c_obj

    discovered_urls: list[str] = []
    if not used_cache and active_domain:
        urls_to_crawl = [f"{base_url}{p}" for p in CANDIDATE_PATHS]
        for cu in draft.candidate_urls:
            cu_host, _ = normalize_domain(cu)
            if cu_host == active_domain and cu not in urls_to_crawl:
                urls_to_crawl.insert(1, cu)

        crawled: set[str] = set()
        idx = 0
        while idx < len(urls_to_crawl) and len(crawled) < 12:
            page_url = urls_to_crawl[idx]
            idx += 1
            if page_url in crawled:
                continue
            crawled.add(page_url)

            html, final_url, is_live = await fetch_html(client, page_url)
            if is_live:
                site_live = True
            if len(crawled) == 1 and final_url:
                landed_host, landed_base = normalize_domain(final_url)
                if landed_host:
                    active_domain, base_url = landed_host, landed_base
            if html:
                extra, corpus = parse_html_page(html, final_url, active_domain, contacts_map, merged_socials, mx_cache)
                corpus_parts.append(corpus)
                for eu in extra:
                    if eu not in discovered_urls:
                        discovered_urls.append(eu)
                    if eu not in crawled and eu not in urls_to_crawl:
                        urls_to_crawl.append(eu)

        if any(c.source_url.startswith("http") for c in contacts_map.values()):
            stage_resolved = "website_http"

        has_em = any(c.contact_type == "email" and c.source_url != "input_sheet" for c in contacts_map.values())
        has_ph = any(c.contact_type == "phone" for c in contacts_map.values())
        if not (has_em and has_ph):
            js_targets = [f"{base_url}{p}" for p in ("", "/pages/contact", "/pages/visit", "/pages/book-an-appointment", "/contact", "/about")]
            for du in discovered_urls[:3]:
                if du not in js_targets:
                    js_targets.append(du)
            for js_url in js_targets[:4]:
                js_html = await browser_mgr.render_html(js_url)
                if js_html:
                    site_live = True
                    _, corpus = parse_html_page(js_html, js_url, active_domain, contacts_map, merged_socials, mx_cache)
                    corpus_parts.append(corpus)
                if any(c.contact_type == "email" and c.source_url != "input_sheet" for c in contacts_map.values()) and any(
                    c.contact_type == "phone" for c in contacts_map.values()
                ):
                    break
            if any(c.source_url.startswith("http") for c in contacts_map.values()) and stage_resolved != "website_http":
                stage_resolved = "website_js"

    combined_corpus = " ".join(corpus_parts)
    for raw_em in draft.candidate_emails:
        clean_em = normalize_email(raw_em)
        if not clean_em or clean_em in contacts_map:
            continue
        em_dom = clean_em.split("@")[-1]
        cat, _, mx_ok = classify_email_live(clean_em, active_domain, mx_cache)
        same_domain = bool(active_domain) and root_domain(em_dom) == root_domain(active_domain)
        if mx_ok and (same_domain or clean_em in combined_corpus):
            contacts_map[clean_em] = ContactOut(
                value=clean_em, contact_type="email", category=cat,
                source_url=f"https://{active_domain}" if same_domain and active_domain else draft.candidate_source,
                confidence="high" if same_domain else "medium", verified=True,
            )
            if stage_resolved in ("unresolved", "input_seed"):
                stage_resolved = "ai_validated"

    empty_soup = BeautifulSoup("", "lxml")
    digits_corpus = re.sub(r"\D", "", combined_corpus)
    for ph_obj in extract_us_phones(" ".join(draft.candidate_phones), empty_soup, draft.candidate_source):
        digits_only = re.sub(r"\D", "", ph_obj.value)[-10:]
        if ph_obj.value not in contacts_map and len(digits_only) == 10 and digits_only in digits_corpus:
            ph_obj.confidence = "medium"
            contacts_map[ph_obj.value] = ph_obj
            if stage_resolved in ("unresolved", "input_seed"):
                stage_resolved = "ai_validated"

    mx_verified = verify_mx_live(active_domain, mx_cache) if active_domain else False
    contacts_list = sorted(contacts_map.values(), key=lambda c: contact_sort_key(c, active_domain))

    live_verified_emails = [
        c for c in contacts_list
        if c.contact_type == "email" and c.category != "compliance" and c.verified and not is_masked(c.value)
    ]
    live_phones = [
        c for c in contacts_list
        if c.contact_type == "phone" and c.verified and not is_masked(c.value)
    ]

    status: Literal["verified_live", "partial", "not_found"]
    if live_verified_emails or (site_live and live_phones):
        status = "verified_live"
    elif (
        contacts_list
        or site_live
        or mx_verified
        or any((merged_socials.linkedin, merged_socials.instagram, merged_socials.facebook, merged_socials.x_twitter))
    ):
        status = "partial"
    else:
        status = "not_found"

    result = CompanyResult(
        company_name=lead.company_name,
        domain=active_domain,
        site_live=site_live,
        mx_verified=mx_verified,
        status=status,
        stage_resolved=stage_resolved,
        contacts=contacts_list,
        socials=merged_socials,
        cached=used_cache,
        checked_at=datetime.now(timezone.utc).isoformat(),
    )
    if active_domain and not used_cache and any(c.source_url != "input_sheet" for c in contacts_list):
        set_cached(active_domain, result.model_dump())
    return result


def _create_job_in_db(leads: list[LeadInput], batch_size: int, account: SDRProviderAccount) -> str:
    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute(
            "INSERT INTO staged_jobs (job_id, batch_size, account_json, created_at) VALUES (?, ?, ?, ?)",
            (job_id, batch_size, account.model_dump_json(), now),
        )
        for idx, lead in enumerate(leads):
            conn.execute(
                "INSERT INTO staged_leads (job_id, row_index, stage1_done, stage2_done, lead_json, updated_at) VALUES (?, ?, 0, 0, ?, ?)",
                (job_id, idx, lead.model_dump_json(), now),
            )
    return job_id


async def _run_stage1_chunk(job_id: str, chunk_size: int, account: SDRProviderAccount) -> dict[str, Any]:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        rows = conn.execute(
            "SELECT id, lead_json FROM staged_leads WHERE job_id = ? AND stage1_done = 0 ORDER BY row_index ASC LIMIT ?",
            (job_id, chunk_size),
        ).fetchall()
    if not rows:
        return {"processed_in_chunk": 0, "remaining_stage1": 0, "ai_warning": ""}

    sem = asyncio.Semaphore(STAGE1_CONCURRENCY)
    async with httpx.AsyncClient() as client:
        async def _one(row_id: int, raw_lead: str) -> tuple[int, str, str]:
            async with sem:
                lead = LeadInput.model_validate_json(raw_lead)
                draft = await stage1_collect_candidate(client, lead, account)
                return row_id, draft.model_dump_json(), draft.ai_note

        done_items = await asyncio.gather(*(_one(rid, rlead) for rid, rlead in rows))

    ai_warning = next((note for _, _, note in done_items if note), "")
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        for rid, draft_json, _ in done_items:
            conn.execute(
                "UPDATE staged_leads SET stage1_done = 1, draft_json = ?, updated_at = ? WHERE id = ?",
                (draft_json, now, rid),
            )
        remaining = conn.execute(
            "SELECT COUNT(*) FROM staged_leads WHERE job_id = ? AND stage1_done = 0", (job_id,)
        ).fetchone()[0]

    return {"processed_in_chunk": len(done_items), "remaining_stage1": int(remaining), "ai_warning": ai_warning}


async def _run_stage2_chunk(job_id: str, chunk_size: int) -> dict[str, int]:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        rows = conn.execute(
            "SELECT id, lead_json, draft_json FROM staged_leads WHERE job_id = ? AND stage2_done = 0 ORDER BY row_index ASC LIMIT ?",
            (job_id, chunk_size),
        ).fetchall()
    if not rows:
        return {"processed_in_chunk": 0, "remaining_stage2": 0}

    sem = asyncio.Semaphore(STAGE2_CONCURRENCY)
    mx_cache: dict[str, bool] = {}

    async with httpx.AsyncClient() as client:
        async def _one(row_id: int, raw_lead: str, raw_draft: str | None) -> tuple[int, str]:
            async with sem:
                lead = LeadInput.model_validate_json(raw_lead)
                draft = CandidateDraft.model_validate_json(raw_draft) if raw_draft else CandidateDraft()
                try:
                    res = await stage2_validate_lead(client, lead, draft, mx_cache)
                except Exception:
                    res = CompanyResult(
                        company_name=lead.company_name, domain="", status="not_found",
                        stage_resolved="unresolved", contacts=[], socials=SocialsOut(),
                        checked_at=datetime.now(timezone.utc).isoformat(),
                    )
                return row_id, res.model_dump_json()

        done_items = await asyncio.gather(*(_one(rid, rlead, rdraft) for rid, rlead, rdraft in rows))

    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        for rid, res_json in done_items:
            conn.execute(
                "UPDATE staged_leads SET stage2_done = 1, result_json = ?, updated_at = ? WHERE id = ?",
                (res_json, now, rid),
            )
        remaining = conn.execute(
            "SELECT COUNT(*) FROM staged_leads WHERE job_id = ? AND stage2_done = 0", (job_id,)
        ).fetchone()[0]

    return {"processed_in_chunk": len(done_items), "remaining_stage2": int(remaining)}


def _collect_job_records(job_id: str) -> tuple[SDRProviderAccount, list[dict[str, Any]]]:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        job_row = conn.execute("SELECT account_json FROM staged_jobs WHERE job_id = ?", (job_id,)).fetchone()
        lead_rows = conn.execute(
            "SELECT lead_json, result_json FROM staged_leads WHERE job_id = ? ORDER BY row_index ASC",
            (job_id,),
        ).fetchall()
    if not job_row or not lead_rows:
        raise HTTPException(status_code=404, detail="Job not found.")

    account = SDRProviderAccount.model_validate_json(job_row[0])
    conf_rank = {"high": 3, "medium": 2, "low": 1}
    conf_label_map = {3: "high", 2: "medium", 1: "low", 0: "none"}
    records: list[dict[str, Any]] = []

    for raw_lead, raw_res in lead_rows:
        lead = LeadInput.model_validate_json(raw_lead)
        r = (
            CompanyResult.model_validate_json(raw_res)
            if raw_res
            else CompanyResult(
                company_name=lead.company_name, domain="", status="not_found",
                stage_resolved="unresolved", contacts=[], socials=SocialsOut(),
                checked_at=datetime.now(timezone.utc).isoformat(),
            )
        )

        discovered_non_comp_emails = [
            c for c in r.contacts
            if c.contact_type == "email" and c.category != "compliance" and c.verified
            and not is_masked(c.value) and c.source_url != "input_sheet"
        ]
        all_verified_email_objs = [
            c for c in r.contacts if c.contact_type == "email" and c.verified and not is_masked(c.value)
        ]
        primary_email_obj = discovered_non_comp_emails[0] if discovered_non_comp_emails else (
            all_verified_email_objs[0] if all_verified_email_objs else None
        )
        outreach_email = primary_email_obj.value if primary_email_obj else ""

        verified_phone_objs = [
            c for c in r.contacts if c.contact_type == "phone" and c.verified and not is_masked(c.value)
        ]
        outreach_phone = verified_phone_objs[0].value if verified_phone_objs else ""
        all_verified_phones = "; ".join(c.value for c in verified_phone_objs)
        outreach_ready = bool(outreach_email or outreach_phone)
        best_conf = max((conf_rank[c.confidence] for c in r.contacts if c.verified), default=0)

        source_url = ""
        if primary_email_obj and primary_email_obj.source_url != "input_sheet":
            source_url = primary_email_obj.source_url
        elif verified_phone_objs:
            source_url = verified_phone_objs[0].source_url
        elif r.domain:
            source_url = f"https://{r.domain}"

        records.append({
            "company_name": r.company_name,
            "first_name": lead.first_name,
            "last_name": lead.last_name,
            "city": lead.city,
            "state": lead.state,
            "store_type": lead.store_type,
            "domain": r.domain,
            "outreach_ready": outreach_ready,
            "verification_status": r.status,
            "outreach_email": outreach_email,
            "outreach_phone": outreach_phone,
            "all_verified_emails": "; ".join(c.value for c in all_verified_email_objs),
            "all_verified_phones": all_verified_phones,
            "faire_email": lead.faire_email,
            "faire_email_status": lead.faire_email_status,
            "instagram": r.socials.instagram or "",
            "facebook": r.socials.facebook or "",
            "linkedin": r.socials.linkedin or "",
            "x_twitter": r.socials.x_twitter or "",
            "max_confidence": conf_label_map[best_conf],
            "stage_resolved": r.stage_resolved,
            "source_url": source_url,
        })

    return account, records


def _parse_uploaded_leads(filename: str, content: bytes) -> list[LeadInput]:
    lower = (filename or "").lower()
    if lower.endswith((".xlsx", ".xls")) or content[:2] == b"PK":
        try:
            import openpyxl
        except ImportError as exc:
            raise HTTPException(status_code=400, detail=f"Excel upload requires 'openpyxl' ({exc}).")
        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        rows: list[dict[str, str]] = []
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            it = ws.iter_rows(values_only=True)
            header_row = next(it, None)
            if not header_row:
                continue
            headers = [str(h or "").strip() for h in header_row]
            for vals in it:
                if not vals or all(v is None or str(v).strip() == "" for v in vals):
                    continue
                rows.append({
                    headers[i]: ("" if vals[i] is None else str(vals[i]).strip())
                    for i in range(min(len(headers), len(vals)))
                    if headers[i]
                })
        wb.close()
    else:
        rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig", errors="ignore"))))

    leads: list[LeadInput] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        norm = {str(k or "").strip().lower(): str(v or "").strip() for k, v in row.items()}
        name = norm.get("company_name") or norm.get("store name") or norm.get("company") or norm.get("name") or ""
        info = norm.get("contact info") or norm.get("contact_info") or norm.get("notes") or ""
        if not name or "duplicate" in info.lower():
            continue

        faire_email = normalize_email(norm.get("faire email") or norm.get("faire_email") or "")
        faire_status = norm.get("faire email status") or norm.get("faire_email_status") or ""
        seed_emails: list[str] = []
        for col in ("faire email", "faire_email", "email", "email found", "email_found"):
            em = normalize_email(norm.get(col, ""))
            if em and em not in seed_emails:
                seed_emails.append(em)
        for em in EMAIL_REGEX.findall(info):
            clean_em = normalize_email(em)
            if clean_em and clean_em not in seed_emails:
                seed_emails.append(clean_em)
        if STRICT_EMAIL_RE.fullmatch(name.strip().lower()):
            name_em = normalize_email(name)
            if name_em and name_em not in seed_emails:
                seed_emails.append(name_em)

        site = norm.get("website") or norm.get("domain") or norm.get("url") or norm.get("company_domain") or ""
        store_type = norm.get("store type") or norm.get("category") or ""
        city = norm.get("city") or ""
        state = norm.get("state") or ""
        hint = " ".join(p for p in (store_type if store_type.lower() != "unknown store" else "", city, state) if p)

        leads.append(
            LeadInput(
                company_name=name,
                first_name=norm.get("first name") or norm.get("first_name") or "",
                last_name=norm.get("last name") or norm.get("last_name") or "",
                city=city,
                state=state,
                store_type=store_type,
                website=site,
                search_hint=hint,
                faire_email=faire_email,
                faire_email_status=faire_status,
                seed_emails=seed_emails,
            )
        )
    return leads


def _build_full_docx(job_id: str, account: SDRProviderAccount, records: list[dict[str, Any]]) -> bytes:
    try:
        from docx import Document
    except ImportError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Word document export requires 'python-docx' ({exc}). Install with: pip install python-docx",
        )

    doc = Document()
    doc.add_heading("SDR Outreach & Verified Contact Report", level=1)
    sdr_label = account.sdr_name or "SDR"
    provider_label = f"{account.provider} ({account.model or 'default'})" if account.provider != "none" else "public-web"
    doc.add_paragraph(
        f"Job ID: {job_id} | SDR: {sdr_label} | AI Connector: {provider_label} | Total Leads: {len(records)}"
    )

    ready_rows = [r for r in records if r["outreach_ready"]]
    social_only_rows = [
        r for r in records
        if not r["outreach_ready"] and any((r["instagram"], r["facebook"], r["linkedin"], r["x_twitter"]))
    ]
    unfound_rows = [r for r in records if r not in ready_rows and r not in social_only_rows]

    doc.add_heading("Summary", level=2)
    doc.add_paragraph(
        f"Appointment-Ready (Email or Phone): {len(ready_rows)} | "
        f"Social Channels Only: {len(social_only_rows)} | "
        f"Needs Manual Check: {len(unfound_rows)}"
    )

    doc.add_heading("1. Ready-to-Contact Leads (Email & Phone)", level=2)
    if not ready_rows:
        doc.add_paragraph("No verified email or phone contacts found yet.")
    else:
        table = doc.add_table(rows=1, cols=6)
        hdr = table.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text, hdr[3].text, hdr[4].text, hdr[5].text = (
            "Company", "Contact", "Email", "Phone", "City / State", "Confidence"
        )
        for r in ready_rows:
            cells = table.add_row().cells
            cells[0].text = str(r["company_name"])
            cells[1].text = f"{r['first_name']} {r['last_name']}".strip()
            cells[2].text = str(r["outreach_email"])
            cells[3].text = str(r["outreach_phone"])
            cells[4].text = ", ".join(p for p in (r["city"], r["state"]) if p)
            cells[5].text = str(r["max_confidence"])

    doc.add_heading("2. Social Channels (Instagram / Facebook / LinkedIn / X)", level=2)
    if not social_only_rows:
        doc.add_paragraph("None.")
    else:
        for r in social_only_rows:
            links = ", ".join(
                ch for ch in (
                    f"Instagram: {r['instagram']}" if r["instagram"] else "",
                    f"Facebook: {r['facebook']}" if r["facebook"] else "",
                    f"LinkedIn: {r['linkedin']}" if r["linkedin"] else "",
                    f"X: {r['x_twitter']}" if r["x_twitter"] else "",
                ) if ch
            )
            loc = ", ".join(p for p in (r["city"], r["state"]) if p)
            doc.add_paragraph(f"• {r['company_name']} ({loc}) — {links}", style="List Bullet")

    doc.add_heading("3. Remaining Leads for Manual Check", level=2)
    if not unfound_rows:
        doc.add_paragraph("None.")
    else:
        for r in unfound_rows:
            loc = ", ".join(p for p in (r["city"], r["state"]) if p)
            extra = f" | Faire Email: {r['faire_email']} ({r['faire_email_status']})" if r["faire_email"] else ""
            doc.add_paragraph(f"• {r['company_name']} ({loc}){extra}", style="List Bullet")

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _sdr_ui_html() -> str:
    default_key_js = json.dumps(UI_DEFAULT_API_KEY)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Outreach Desk</title>
  <link rel="icon" href="data:," />
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b;
      --border: #e2e8f0; --primary: #0f172a; --primary-hover: #1e293b;
      --accent: #2563eb; --ok-bg: #dcfce7; --ok-text: #166534;
      --warn-bg: #fef3c7; --warn-text: #92400e;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
    .container {{ max-width: 920px; margin: 40px auto; padding: 0 20px 72px; }}
    .top {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 24px; gap: 16px; }}
    .top h1 {{ margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }}
    .top p {{ margin: 4px 0 0; color: var(--muted); font-size: 14px; }}
    .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 24px; margin-bottom: 18px; }}
    .step-tag {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 4px; }}
    .panel h2 {{ margin: 0 0 16px; font-size: 16px; font-weight: 650; }}
    .row-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
    @media (max-width: 720px) {{ .row-3 {{ grid-template-columns: 1fr; }} }}
    label {{ display: block; font-size: 12.5px; font-weight: 600; color: #334155; margin-bottom: 6px; }}
    input, select {{ width: 100%; padding: 10px 12px; border: 1px solid var(--border); border-radius: 10px; font-size: 14px; color: var(--text); background: #fff; }}
    input:focus, select:focus {{ outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    button {{ border: 1px solid transparent; border-radius: 10px; padding: 10px 16px; font-size: 13.5px; font-weight: 600; cursor: pointer; }}
    button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
    .btn-dark {{ background: var(--primary); color: #fff; }}
    .btn-dark:hover:not(:disabled) {{ background: var(--primary-hover); }}
    .btn-blue {{ background: var(--accent); color: #fff; }}
    .btn-soft {{ background: #f1f5f9; color: var(--text); border-color: var(--border); }}
    .bar-bg {{ height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 12px 0 16px; }}
    .bar-fill {{ height: 100%; width: 0%; background: var(--accent); transition: width 0.25s ease; }}
    .metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    @media (max-width: 720px) {{ .metrics {{ grid-template-columns: repeat(2, 1fr); }} }}
    .metric {{ border: 1px solid var(--border); border-radius: 12px; padding: 14px; background: #fafbfc; }}
    .metric .v {{ font-size: 22px; font-weight: 700; }}
    .metric .k {{ font-size: 12px; color: var(--muted); }}
    .notice {{ margin-top: 14px; padding: 11px 14px; border-radius: 10px; font-size: 13px; background: #f1f5f9; color: #1e293b; }}
    .notice.ok {{ background: var(--ok-bg); color: var(--ok-text); font-weight: 600; }}
    .notice.warn {{ background: var(--warn-bg); color: var(--warn-text); }}
    .table-box {{ overflow-x: auto; margin-top: 10px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 10px 8px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-text); }}
    .badge-wait {{ background: #f1f5f9; color: #475569; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="top">
      <div>
        <h1>Outreach Desk</h1>
        <p>Upload your lead sheet, let batches of 30 run automatically, and download your report when notified.</p>
      </div>
      <details>
        <summary style="cursor:pointer;font-size:12.5px;color:var(--muted);">Access Key</summary>
        <div style="margin-top:8px;width:220px;"><input id="wsKey" type="password" placeholder="Workspace key" /></div>
      </details>
    </div>

    <div class="panel">
      <div class="step-tag">Step 1</div>
      <h2>Connect Your Account & Upload Lead Sheet</h2>
      <div class="row-3">
        <div><label for="sdrName">Your Name</label><input id="sdrName" type="text" placeholder="Your name" /></div>
        <div>
          <label for="provider">AI Account</label>
          <select id="provider" onchange="onProviderChange()">
            <option value="gemini">Gemini</option>
            <option value="claude">Claude</option>
            <option value="openai">ChatGPT</option>
            <option value="none">No AI (Web Only)</option>
          </select>
        </div>
        <div><label for="aiKey">AI API Key</label><input id="aiKey" type="password" placeholder="Paste your API key" /></div>
      </div>
      <div class="row-3" style="margin-top:14px;">
        <div><label for="aiModel">Model (Optional)</label><input id="aiModel" type="text" placeholder="gemini-2.0-flash" /></div>
        <div><label for="leadFile">Lead Spreadsheet (.xlsx or .csv)</label><input id="leadFile" type="file" accept=".xlsx,.xls,.csv" /></div>
        <div><label for="batchSize">Batch Size</label><input id="batchSize" type="number" min="1" max="50" value="30" /></div>
      </div>
      <div class="actions">
        <button id="btnAuto" class="btn-dark" onclick="startAndAutoRun()">Upload & Run All Automatically</button>
      </div>
    </div>

    <div class="panel">
      <div class="step-tag">Step 2</div>
      <h2>Progress & Report</h2>
      <div style="display:flex;justify-content:space-between;font-size:12.5px;color:var(--muted);">
        <span id="jobMeta">Waiting for a file upload</span>
        <span id="batchMeta">Pass 1: 0/0 • Pass 2: 0/0</span>
      </div>
      <div class="bar-bg"><div id="barFill" class="bar-fill"></div></div>
      <div class="actions">
        <button id="btnDocx" class="btn-blue" disabled onclick="downloadReport('export.docx')">Download Full Doc (.docx)</button>
        <button id="btnCsv" class="btn-soft" disabled onclick="downloadReport('export.csv')">Download CSV</button>
      </div>
      <div class="metrics" style="margin-top:16px;">
        <div class="metric"><div id="mTotal" class="v">0</div><div class="k">Total Leads</div></div>
        <div class="metric"><div id="mReady" class="v">0</div><div class="k">Outreach Ready</div></div>
        <div class="metric"><div id="mEmail" class="v">0</div><div class="k">Verified Emails</div></div>
        <div class="metric"><div id="mPhone" class="v">0</div><div class="k">Verified Phones</div></div>
      </div>
      <div id="notice" class="notice">Upload a spreadsheet and click "Upload & Run All Automatically".</div>
    </div>

    <div class="panel">
      <div class="step-tag">Step 3</div>
      <h2>Collected Contacts Preview</h2>
      <div class="table-box">
        <table>
          <thead><tr><th>Store / Company</th><th>Contact</th><th>Email</th><th>Phone</th><th>Location</th><th>Status</th></tr></thead>
          <tbody id="rowsBody"><tr><td colspan="6" style="color:var(--muted);">No leads processed yet.</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const DEFAULT_KEY = {default_key_js};
    const MODEL_DEFAULTS = {{ gemini: "gemini-2.0-flash", claude: "claude-sonnet-4-6", openai: "gpt-4o-mini", none: "" }};
    let jobId = "";

    function onProviderChange() {{
      const pr = document.getElementById("provider").value;
      const mdl = document.getElementById("aiModel");
      if (!mdl.value || Object.values(MODEL_DEFAULTS).includes(mdl.value)) mdl.value = MODEL_DEFAULTS[pr] || "";
      localStorage.setItem("sdr_provider", pr);
    }}

    function init() {{
      for (const [id, key, def] of [
        ["wsKey", "ws_key", DEFAULT_KEY || ""],
        ["sdrName", "sdr_name", ""],
        ["provider", "sdr_provider", "gemini"],
        ["aiKey", "sdr_ai_key", ""],
      ]) {{
        const el = document.getElementById(id);
        el.value = localStorage.getItem(key) || def;
        el.addEventListener("change", () => localStorage.setItem(key, el.value));
      }}
      const mdl = document.getElementById("aiModel");
      mdl.value = localStorage.getItem("sdr_model") || MODEL_DEFAULTS[document.getElementById("provider").value] || "gemini-2.0-flash";
      mdl.addEventListener("change", () => localStorage.setItem("sdr_model", mdl.value));
    }}

    function headers() {{
      const k = document.getElementById("wsKey").value.trim();
      return k ? {{ "X-API-Key": k }} : {{}};
    }}

    function setNotice(text, cls = "") {{
      const el = document.getElementById("notice");
      el.textContent = text;
      el.className = "notice" + (cls ? " " + cls : "");
    }}

    function setBusy(busy) {{
      document.getElementById("btnAuto").disabled = busy;
      document.getElementById("btnDocx").disabled = busy || !jobId;
      document.getElementById("btnCsv").disabled = busy || !jobId;
    }}

    async function syncStatus() {{
      if (!jobId) return null;
      const res = await fetch(`/v1/jobs/${{jobId}}/status`, {{ headers: headers() }});
      if (!res.ok) return null;
      const s = await res.json();
      document.getElementById("batchMeta").textContent = `Pass 1: ${{s.stage1_done}}/${{s.total}} • Pass 2: ${{s.stage2_done}}/${{s.total}}`;
      const doneUnits = s.stage1_done + s.stage2_done;
      const totalUnits = Math.max(1, s.total * 2);
      document.getElementById("barFill").style.width = `${{Math.round((doneUnits / totalUnits) * 100)}}%`;
      return s;
    }}

    async function startAndAutoRun() {{
      const fi = document.getElementById("leadFile");
      if (!fi.files.length) {{
        setNotice("Choose an .xlsx or .csv file first.", "warn");
        return;
      }}
      const bs = parseInt(document.getElementById("batchSize").value || "30", 10);
      const nm = encodeURIComponent(document.getElementById("sdrName").value.trim());
      const pr = encodeURIComponent(document.getElementById("provider").value);
      const ak = encodeURIComponent(document.getElementById("aiKey").value.trim());
      const md = encodeURIComponent(document.getElementById("aiModel").value.trim());
      const fd = new FormData();
      fd.append("file", fi.files[0]);

      setBusy(true);
      setNotice("Uploading file and starting automatic 30-row batches...");
      let aiWarn = "";
      try {{
        const upRes = await fetch(`/v1/jobs/upload?batch_size=${{bs}}&sdr_name=${{nm}}&provider=${{pr}}&ai_api_key=${{ak}}&ai_model=${{md}}`, {{
          method: "POST", headers: headers(), body: fd
        }});
        const upData = await upRes.json();
        if (!upRes.ok) throw new Error(upData.detail || "Upload failed");
        jobId = upData.job_id;
        document.getElementById("jobMeta").textContent = `Job ${{jobId.slice(0, 8)}} • Batch: ${{upData.batch_size}}`;
        document.getElementById("mTotal").textContent = upData.total_leads;
        await syncStatus();

        while (true) {{
          const st = await syncStatus();
          if (!st || st.stage1_done >= st.total) break;
          setNotice(`Running Pass 1 batch of ${{bs}} (${{st.stage1_done}}/${{st.total}} done)...`);
          const r1 = await fetch("/v1/jobs/stage1", {{
            method: "POST",
            headers: {{ ...headers(), "Content-Type": "application/json" }},
            body: JSON.stringify({{ job_id: jobId, max_batches: 1, batch_size: bs }})
          }});
          const d1 = await r1.json();
          if (!r1.ok) throw new Error(d1.detail || "Pass 1 failed");
          if (d1.ai_warning) aiWarn = d1.ai_warning;
          await syncStatus();
        }}

        while (true) {{
          const st = await syncStatus();
          if (!st || st.stage2_done >= st.total) break;
          setNotice(`Running Pass 2 verification batch of ${{bs}} (${{st.stage2_done}}/${{st.total}} done)...`);
          const r2 = await fetch("/v1/jobs/stage2", {{
            method: "POST",
            headers: {{ ...headers(), "Content-Type": "application/json" }},
            body: JSON.stringify({{ job_id: jobId, max_batches: 1, batch_size: bs }})
          }});
          const d2 = await r2.json();
          if (!r2.ok) throw new Error(d2.detail || "Pass 2 failed");
          await syncStatus();
        }}

        await loadResults();
        const readyCount = document.getElementById("mReady").textContent;
        const msg = `Done! All batches completed (${{readyCount}} outreach-ready leads). Your report is ready to download.` +
          (aiWarn ? ` Note: AI returned "${{aiWarn}}"` : "");
        setNotice(msg, aiWarn ? "warn" : "ok");
        if ("Notification" in window && Notification.permission === "granted") {{
          new Notification("Outreach Desk", {{ body: msg }});
        }}
      }} catch (e) {{
        setNotice(e.message, "warn");
      }} finally {{
        setBusy(false);
      }}
    }}

    async function loadResults() {{
      if (!jobId) return;
      const res = await fetch(`/v1/jobs/${{jobId}}/results`, {{ headers: headers() }});
      if (!res.ok) return;
      const data = await res.json();
      const rows = data.results || [];
      document.getElementById("mTotal").textContent = data.total_collected || rows.length;
      document.getElementById("mReady").textContent = rows.filter(r => r.outreach_ready).length;
      document.getElementById("mEmail").textContent = rows.filter(r => r.outreach_email).length;
      document.getElementById("mPhone").textContent = rows.filter(r => r.outreach_phone).length;

      const body = document.getElementById("rowsBody");
      if (!rows.length) {{
        body.innerHTML = '<tr><td colspan="6" style="color:var(--muted);">No leads collected yet.</td></tr>';
        return;
      }}
      body.innerHTML = rows.slice(0, 50).map(r => {{
        const person = `${{r.first_name || ""}} ${{r.last_name || ""}}`.trim() || "—";
        const loc = [r.city, r.state].filter(Boolean).join(", ") || "—";
        const pill = r.outreach_ready ? '<span class="badge badge-ok">Ready</span>' : '<span class="badge badge-wait">Review</span>';
        return `<tr><td><strong>${{esc(r.company_name)}}</strong></td><td>${{esc(person)}}</td><td>${{esc(r.outreach_email || "—")}}</td><td>${{esc(r.outreach_phone || "—")}}</td><td>${{esc(loc)}}</td><td>${{pill}}</td></tr>`;
      }}).join("");
    }}

    async function downloadReport(kind) {{
      if (!jobId) return;
      setBusy(true);
      try {{
        const res = await fetch(`/v1/jobs/${{jobId}}/${{kind}}`, {{ headers: headers() }});
        if (!res.ok) {{
          const err = await res.json().catch(() => ({{}}));
          throw new Error(err.detail || "Export failed");
        }}
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = kind === "export.docx" ? `outreach_report_${{jobId.slice(0, 8)}}.docx` : `leads_${{jobId.slice(0, 8)}}.csv`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        setNotice(`Downloaded ${{a.download}}`, "ok");
      }} catch (e) {{
        setNotice(e.message, "warn");
      }} finally {{
        setBusy(false);
      }}
    }}

    function esc(s) {{
      return String(s).replace(/[&<>"']/g, m => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }}[m]));
    }}

    init();
  </script>
</body>
</html>
"""


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    await browser_mgr.start()
    yield
    await browser_mgr.stop()


app = FastAPI(title="Outreach Desk", version="3.5.0", lifespan=lifespan)


async def require_api_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/", response_class=HTMLResponse)
async def sdr_ui() -> HTMLResponse:
    return HTMLResponse(content=_sdr_ui_html())


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "stage_batch_size": STAGE_BATCH_SIZE}


@app.post("/v1/jobs/upload", dependencies=[Depends(require_api_key)])
async def upload_job(
    file: UploadFile = File(...),
    batch_size: int = Query(default=STAGE_BATCH_SIZE, ge=1, le=50),
    sdr_name: str = Query(default=""),
    provider: Literal["gemini", "claude", "openai", "none"] = Query(default="none"),
    ai_api_key: str = Query(default=""),
    ai_model: str = Query(default=""),
) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    leads = _parse_uploaded_leads(file.filename or "", content)
    if not leads:
        raise HTTPException(status_code=400, detail="No valid company/store rows found.")
    account = SDRProviderAccount(sdr_name=sdr_name, provider=provider, api_key=ai_api_key, model=ai_model)
    job_id = _create_job_in_db(leads, batch_size, account)
    return {"job_id": job_id, "total_leads": len(leads), "batch_size": batch_size, "provider": provider}


@app.post("/v1/jobs/stage1", dependencies=[Depends(require_api_key)])
async def run_stage1(req: RunStageRequest) -> dict:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        job = conn.execute("SELECT batch_size, account_json FROM staged_jobs WHERE job_id = ?", (req.job_id,)).fetchone()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    size = req.batch_size or int(job[0])
    account = req.account_override or SDRProviderAccount.model_validate_json(job[1])
    processed = remaining = 0
    ai_warning = ""
    for _ in range(req.max_batches):
        stats = await _run_stage1_chunk(req.job_id, size, account)
        processed += stats["processed_in_chunk"]
        remaining = stats["remaining_stage1"]
        if stats.get("ai_warning"):
            ai_warning = stats["ai_warning"]
        if stats["processed_in_chunk"] == 0 or remaining == 0:
            break
    return {"job_id": req.job_id, "stage": 1, "processed_this_call": processed, "remaining": remaining, "ai_warning": ai_warning}


@app.post("/v1/jobs/stage2", dependencies=[Depends(require_api_key)])
async def run_stage2(req: RunStageRequest) -> dict:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        job = conn.execute("SELECT batch_size FROM staged_jobs WHERE job_id = ?", (req.job_id,)).fetchone()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    size = req.batch_size or int(job[0])
    processed = remaining = 0
    for _ in range(req.max_batches):
        stats = await _run_stage2_chunk(req.job_id, size)
        processed += stats["processed_in_chunk"]
        remaining = stats["remaining_stage2"]
        if stats["processed_in_chunk"] == 0 or remaining == 0:
            break
    return {"job_id": req.job_id, "stage": 2, "processed_this_call": processed, "remaining": remaining}


@app.get("/v1/jobs/{job_id}/status", dependencies=[Depends(require_api_key)])
async def job_status(job_id: str) -> dict:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN stage1_done = 1 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN stage2_done = 1 THEN 1 ELSE 0 END)
            FROM staged_leads WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
    if not row or not row[0]:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job_id": job_id, "total": int(row[0]), "stage1_done": int(row[1] or 0), "stage2_done": int(row[2] or 0)}


@app.get("/v1/jobs/{job_id}/results", dependencies=[Depends(require_api_key)])
async def collect_all_results(job_id: str) -> dict:
    account, records = _collect_job_records(job_id)
    return {
        "job_id": job_id,
        "sdr_name": account.sdr_name,
        "provider": account.provider,
        "total_collected": len(records),
        "outreach_ready_count": sum(1 for r in records if r["outreach_ready"]),
        "results": records,
    }


@app.get("/v1/jobs/{job_id}/export.csv", dependencies=[Depends(require_api_key)])
async def export_job_csv(job_id: str) -> StreamingResponse:
    _, records = _collect_job_records(job_id)
    cols = [
        "company_name", "first_name", "last_name", "city", "state", "store_type",
        "domain", "outreach_ready", "verification_status", "outreach_email", "outreach_phone",
        "all_verified_emails", "all_verified_phones", "faire_email", "faire_email_status",
        "instagram", "facebook", "linkedin", "x_twitter", "max_confidence",
        "stage_resolved", "source_url",
    ]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(cols)
    for r in records:
        writer.writerow([r.get(c, "") for c in cols])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=enriched_{job_id[:8]}.csv"},
    )


@app.get("/v1/jobs/{job_id}/export.docx", dependencies=[Depends(require_api_key)])
async def export_job_docx(job_id: str) -> StreamingResponse:
    account, records = _collect_job_records(job_id)
    doc_bytes = _build_full_docx(job_id, account, records)
    return StreamingResponse(
        iter([doc_bytes]),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename=sdr_outreach_{job_id[:8]}.docx"},
    )