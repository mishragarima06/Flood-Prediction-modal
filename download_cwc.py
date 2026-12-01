
from pathlib import Path
from urllib.parse import urljoin, urlparse
import re
import requests
from bs4 import BeautifulSoup

PAGE_URL = (
    "https://nwdp.nwic.gov.in/en/dataset/"
    "river-water-level-telemetry-hourly-central-water-commission-cwc"
)

OUT_DIR = Path("data/raw/cwc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

response = session.get(PAGE_URL, timeout=60)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

resources = {}

for link in soup.find_all("a", href=True):
    url = urljoin(PAGE_URL, link["href"])
    path = urlparse(url).path
    filename = Path(path).name

    # Only downloadable CSV resources
    if "/download/" not in path.lower():
        continue
    if not filename.lower().endswith(".csv"):
        continue

    # Keep recent historical/future-period resources
    if not re.search(r"2021[_-]2025|2026[_-]2030", filename):
        continue

    resources[url] = filename

print(f"CSV resources discovered: {len(resources)}")

if not resources:
    print("No matching CSV links found.")
    print("The portal page structure may have changed.")
    raise SystemExit(1)

success = 0

for url, filename in resources.items():
    destination = OUT_DIR / filename

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {filename}")
        success += 1
        continue

    try:
        print(f"Downloading: {filename}")

        with session.get(
            url, stream=True, timeout=120
        ) as r:
            r.raise_for_status()

            content_type = r.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" in content_type:
                print("Skipped: server returned an HTML page")
                continue

            with open(destination, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)

        if destination.stat().st_size == 0:
            destination.unlink()
            print("Skipped: empty file")
            continue

        success += 1
        print(f"Saved: {destination}")

    except Exception as exc:
        print(f"Failed: {filename} - {exc}")

print(f"\nCompleted: {success}/{len(resources)} files")
print(f"Output folder: {OUT_DIR.resolve()}")
