"""
Phase 0, scrape round 2: evidence on how customers REACT to payment failure
and recovery contact (cancellation, annoyance, channel preference).

Round 1 (scrape_phase0.py) collected recovery rates and decline mix.
Round 2 targets the gap: anything that says how contact frequency or channel
affects customer behaviour. Output is used to (a) check the ORDERING of the
questionnaire friction weights and (b) anchor their absolute scale.

Ethics and defensibility notes:
- Only public article text is saved. No usernames, emails or profile data.
- robots.txt is checked before every request, and skipped pages are logged.
- Paywalled or blocked pages are skipped, not worked around.
Run:  python scrape_friction_v2.py
"""
import csv
import re
import time
from datetime import date
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

SOURCES = [
    # Consumer survey coverage on billing problems and cancellation
    "https://glenbrook.com/payments_news/one-in-three-consumers-have-cancelled-subscription-due-to-billing-issues/",
    "https://chainstoreage.com/one-three-consumers-have-cancelled-subscription-due-billing-issues",
    "https://www.pymnts.com/subscriptions/2021/80-percent-consumers-have-at-least-one-subscription-but-declined-payments-are-dominant-threat/",
    "https://pymnts.com/?p=1176407",   # Failed subscription payments hurt, but don't have to end in cancellation
    "https://www.pymnts.com/?p=1198012",  # 27% of subscribers had a declined payment
    # Dunning practice guides (email frequency, channels)
    "https://ordwaylabs.com/faqs/dunning-emails-quick-qa-guide/",
    "https://docs.flycode.com/docs/dunning-management-2026-guide",
    # Public practitioner forum thread (qualitative: retries and emails before cancelling)
    "https://community.web2wave.com/t/how-do-you-handle-dunning-for-web-subscriptions-whats-the-right-number-of-retries-and-emails-before-you-just-cancel-their-account-and-move-on/925",
    # Adjacent domain (late payment reminders by banks): channel preference only, flag as adjacent
    "https://ffnews.com/newsarticle/survey-banks-pick-wrong-channel-to-remind-uk-consumers-of-late-payments/",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

KEYWORDS = re.compile(
    r"(cancel|annoy|frustrat|unsubscrib|fatigue|too many|aggressive|irritat|"
    r"abandon|never return|switch|prefer|respondent|survey|reminder|text message|sms)",
    re.IGNORECASE,
)
STAT = re.compile(r"\d+([.,]\d+)?\s?(%|percent)", re.IGNORECASE)


def allowed_by_robots(url):
    """Return True if robots.txt allows fetching this URL (True if robots.txt is unreachable)."""
    parts = urlparse(url)
    rp = robotparser.RobotFileParser()
    rp.set_url(f"{parts.scheme}://{parts.netloc}/robots.txt")
    try:
        rp.read()
        return rp.can_fetch("*", url)
    except Exception:
        return True


def scrape_page(url):
    if not allowed_by_robots(url):
        print("  SKIPPED: robots.txt disallows this page")
        return []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  FAILED: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    found = []
    for tag in soup.find_all(["p", "li"]):
        text = tag.get_text(" ", strip=True)
        if len(text) < 30 or not KEYWORDS.search(text):
            continue
        kind = "stat" if STAT.search(text) else "qualitative"
        found.append((kind, text))
    return found


def main():
    today = date.today().isoformat()
    rows = []
    for url in SOURCES:
        print(f"Scraping: {url}")
        results = scrape_page(url)
        stats = sum(1 for k, _ in results if k == "stat")
        print(f"  {len(results)} lines kept ({stats} with a percentage)")
        for kind, text in results:
            rows.append({"source_url": url, "scraped_date": today, "kind": kind, "text": text})
        time.sleep(2)  # be polite

    out = "phase0_friction_evidence.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_url", "scraped_date", "kind", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDone. {len(rows)} lines saved to {out}")


if __name__ == "__main__":
    main()
