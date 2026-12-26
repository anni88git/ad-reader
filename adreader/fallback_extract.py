"""OCR-only fallback extractor used when every AI provider is unavailable or deferred past cap.

Never guesses: every filled field carries the exact OCR line as `evidence`, and after validation
`apply_degraded_review_caps()` forces every filled field to `review` with confidence <= 0.6.
"""
from __future__ import annotations

import re
import sqlite3

from . import normalize as nz
from .config import DB_PATH
from .ocr import OCRResult
from .schema import AdRecord, Ev, FieldStatus, RawExtraction, RawPrice
from .validate import ID_PATTERNS, _PHONE_IN_TEXT

DEGRADED_FLAG = "OCR-only result: AI models were unavailable"
DEGRADED_MAX_CONF = 0.6

_SOCIAL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z][A-Za-z0-9._]{2,30}\b")
_PRICE_CUE_RE = re.compile(r"(?:₹|rs\.?|inr|रु\.?|रू\.?|lakh|lac|crore|emi)", re.I)
_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr|रु\.?|रू\.?)?\s*\d[\d,\s]*(?:\.\d+)?(?:\s*(?:lakh|lac|lakhs|lacs|crore|cr|/-|लाख|करोड़))?",
    re.I,
)
_OFFER_WORDS_RE = re.compile(
    r"\b(?:off|discount|save|savings|saving|cashback|bonus|exchange|worth|benefit|benefits|free)\b|छूट|बचत|कैशबैक|लाभ",
    re.I,
)
_SCRIPT_LANG = {
    "latin": "English",
    "devanagari": "Hindi",
    "tamil": "Tamil",
    "telugu": "Telugu",
    "kannada": "Kannada",
}


def _line_height(line) -> float:
    try:
        ys = [pt[1] for pt in line.box]
        return float(max(ys) - min(ys))
    except Exception:
        return 0.0


def _match_brand_from_master(ocr: OCRResult, matcher=None) -> tuple[Ev, Ev]:
    """Return `(brand_ev, category_ev)` matched strictly against master DB brand names/aliases."""
    if matcher is None and not DB_PATH.exists():
        return Ev(), Ev()
    try:
        from .matcher import default_matcher
        m = matcher or default_matcher()
        brands = m.tables.get("brands", [])
        categories = {c.id: c.name for c in m.tables.get("categories", [])}
    except (sqlite3.Error, OSError, KeyError, Exception):
        return Ev(), Ev()

    line_keys = [(l, nz.key(l.norm)) for l in ocr.lines if nz.key(l.norm)]
    best = None  # (len(alias_key), brand, line.norm)
    for b in brands:
        for alias in b.names:
            ak = nz.key(alias)
            if len(ak) < 3:
                continue
            for l, lk in line_keys:
                if ak == lk or (len(ak) >= 4 and ak in lk):
                    # Prefer exact line matches, then longer brand names
                    score = (1 if ak == lk else 0, len(ak))
                    if best is None or score > best[0]:
                        best = (score, b, l.norm)
    if best is None:
        return Ev(), Ev()
    _, brand, ev_line = best
    brand_ev = Ev(value=brand.name, evidence=ev_line)
    cat_ev = Ev()
    cat_id = brand.extra.get("category_id") if isinstance(brand.extra, dict) else None
    if cat_id is not None and cat_id in categories:
        cat_ev = Ev(value=categories[cat_id], evidence=ev_line)
    return brand_ev, cat_ev


def extract_from_ocr(ocr: OCRResult | None, matcher=None) -> RawExtraction:
    """Best-effort deterministic extraction from OCR lines only."""
    if not ocr or not ocr.lines:
        return RawExtraction(uncertain_notes=[DEGRADED_FLAG])

    languages = []
    seen_scripts: set[str] = set()
    for l in ocr.lines:
        if l.script in _SCRIPT_LANG and l.script not in seen_scripts:
            seen_scripts.add(l.script)
            languages.append(_SCRIPT_LANG[l.script])

    brand_ev, cat_ev = _match_brand_from_master(ocr, matcher=matcher)
    brand_key = nz.key(brand_ev.value) if brand_ev.value else ""

    # Headline: tallest text line that is not solely the matched brand name
    headline_ev = Ev()
    for l in sorted(ocr.lines, key=_line_height, reverse=True):
        txt = (l.norm or "").strip()
        if not txt or len(nz.key(txt)) < 4:
            continue
        if brand_key and nz.key(txt) == brand_key:
            continue
        headline_ev = Ev(value=txt, evidence=txt)
        break

    phones: list[Ev] = []
    seen_phones: set[str] = set()
    emails: list[Ev] = []
    seen_emails: set[str] = set()
    websites: list[Ev] = []
    seen_sites: set[str] = set()
    socials: list[Ev] = []
    seen_socials: set[str] = set()
    refs: list[Ev] = []
    seen_refs: set[str] = set()
    prices: list[RawPrice] = []
    offers: list[Ev] = []
    seen_offers: set[str] = set()

    for l in ocr.lines:
        txt = (l.norm or "").strip()
        if not txt:
            continue
        # Phones (reusing validate._PHONE_IN_TEXT + normalize.parse_phone)
        for m in _PHONE_IN_TEXT.finditer(txt):
            p = nz.parse_phone(m.group(0))
            if p.valid and len(p.number) >= 10 and p.number not in seen_phones:
                seen_phones.add(p.number)
                phones.append(Ev(value=m.group(0).strip(), evidence=txt))
        # Emails (reusing normalize._EMAIL)
        for m in nz._EMAIL.finditer(txt):
            em = m.group(0).lower()
            if em not in seen_emails:
                seen_emails.add(em)
                emails.append(Ev(value=em, evidence=txt))
        # Websites (reusing normalize._DOMAIN; skip email domains)
        if "@" not in txt:
            for m in nz._DOMAIN.finditer(txt):
                dom = m.group(0).lower().rstrip(".,;")
                if dom not in seen_sites and not dom.startswith("0."):
                    seen_sites.add(dom)
                    websites.append(Ev(value=dom, evidence=txt))
        # Social handles
        for m in _SOCIAL_RE.finditer(txt):
            h = m.group(0)
            if h.lower() not in seen_socials:
                seen_socials.add(h.lower())
                socials.append(Ev(value=h, evidence=txt))
        # Reference / regulatory IDs (reusing validate.ID_PATTERNS)
        for _, pat in ID_PATTERNS:
            for m in pat.finditer(txt):
                val = m.group(0).strip()
                k = nz.key(val)
                if k and k not in seen_refs:
                    seen_refs.add(k)
                    refs.append(Ev(value=val, evidence=txt))
        # Prices vs offers
        if _PRICE_CUE_RE.search(txt):
            if _OFFER_WORDS_RE.search(txt):
                ok = nz.key(txt)
                if ok and ok not in seen_offers:
                    seen_offers.add(ok)
                    offers.append(Ev(value=txt, evidence=txt))
            else:
                am = _AMOUNT_RE.search(txt)
                if am and any(ch.isdigit() for ch in am.group(0)):
                    amt_s = am.group(0).strip()
                    label = (txt[:am.start()] + " " + txt[am.end():]).strip(" :-|/,") or None
                    prices.append(RawPrice(amount_text=amt_s, label=label))

    return RawExtraction(
        language=languages,
        brand=brand_ev,
        category=cat_ev,
        headline=headline_ev,
        prices=prices,
        offers=offers,
        phones=phones,
        emails=emails,
        websites=websites,
        social_handles=socials,
        reference_numbers=refs,
        uncertain_notes=[DEGRADED_FLAG],
    )


def apply_degraded_review_caps(rec: AdRecord) -> AdRecord:
    """Force every filled field to `review` with confidence <= 0.6 and attach degraded flag."""
    for _, fr in rec.all_results():
        if fr.value not in (None, "", []):
            fr.status = FieldStatus.review
            fr.confidence = min(fr.confidence, DEGRADED_MAX_CONF)
            if DEGRADED_FLAG not in fr.reasons:
                fr.reasons.append(DEGRADED_FLAG)
    if DEGRADED_FLAG not in rec.record_flags:
        rec.record_flags.insert(0, DEGRADED_FLAG)
    return rec
