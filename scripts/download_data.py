"""Download the latest MedlinePlus Health Topics XML into data/raw/.

Run from the project root:
    python -m scripts.download_data
"""

import re
import zipfile
from io import BytesIO
from urllib.parse import urljoin

import httpx

from app.config import settings

ZIP_PATTERN = re.compile(
    r'href="([^"]*mplus_topics_compressed_(\d{4}-\d{2}-\d{2})\.zip)"'
)
HEADERS = {"User-Agent": "medlineplus-rag-learning-project"}


def find_latest_zip_url() -> tuple[str, str]:
    """Scrape the MedlinePlus XML page and return (zip_url, date) for the newest file."""
    response = httpx.get(
        settings.medlineplus_xml_page,
        headers=HEADERS,
        timeout=30,
        follow_redirects=True,
    )
    response.raise_for_status()

    matches = ZIP_PATTERN.findall(response.text)
    if not matches:
        raise RuntimeError("No compressed Health Topic XML link found on the page.")

    href, date = max(matches, key=lambda m: m[1])
    return urljoin(settings.medlineplus_xml_page, href), date


def download_latest() -> None:
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    zip_url, date = find_latest_zip_url()
    output_path = settings.raw_data_dir / f"mplus_topics_{date}.xml"

    if output_path.exists():
        print(f"Already downloaded: {output_path}")
        return

    print(f"Downloading {zip_url}")
    response = httpx.get(zip_url, headers=HEADERS, timeout=120, follow_redirects=True)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        xml_names = [name for name in archive.namelist() if name.endswith(".xml")]
        if not xml_names:
            raise RuntimeError("No XML file found inside the downloaded zip.")
        output_path.write_bytes(archive.read(xml_names[0]))

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved {output_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    download_latest()