import requests
from bs4 import BeautifulSoup
import re
import csv
import time
from datetime import date

# The sources from Phase 0, section 3 of the reference doc.
# Add or remove URLs here freely.
SOURCES = [
    "https://www.checkout.com/blog/when-should-merchants-prepare-for-soft-declines",
    "https://recurly.com/research/churn-rate-benchmarks/",
    "https://churnkey.co/blog/involuntary-churn-benchmarks/",
    "https://baremetrics.com/blog/involuntary-churn",
    "https://churnkey.co/blog/stripe-smart-retries",
]

# A pattern that matches things like "20-40%", "$129 billion", "70%", "9x"
STAT_PATTERN = re.compile(r"\d+([.,]\d+)?\s?(%|x|\$|billion|million)", re.IGNORECASE)

# Some sites block requests that don't look like they're coming from a browser.
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def scrape_page(url):
    """Fetch one page and return a list of paragraphs that look like they contain a stat."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()  # raises an error if the page didn't load (404, 403, etc.)
    except requests.RequestException as e:
        print(f"  FAILED: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    paragraphs = soup.find_all("p")

    candidates = []
    for p in paragraphs:
        text = p.get_text(strip=True)
        if STAT_PATTERN.search(text) and len(text) > 20:  # skip short/empty fragments
            candidates.append(text)
    return candidates

def main():
    today = date.today().isoformat()
    rows = []

    for url in SOURCES:
        print(f"Scraping: {url}")
        stats = scrape_page(url)
        print(f"  Found {len(stats)} candidate stat lines")
        for line in stats:
            rows.append({"source_url": url, "scraped_date": today, "text": line})
        time.sleep(2)  # be polite, don't hammer the server with rapid requests

    output_file = "phase0_scraped_stats.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_url", "scraped_date", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. {len(rows)} candidate stat lines saved to {output_file}")

if __name__ == "__main__":
    main()
