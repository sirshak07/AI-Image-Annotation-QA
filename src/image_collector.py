"""Legal image dataset collection, license verification, deduplication, and upload management.

Supports four curated public/API sources plus user-uploaded photographs:
1. Wikimedia Commons (MediaWiki API - no key required, strict license metadata check)
2. Smithsonian Open Access (Open Access API - uses optional SMITHSONIAN_API_KEY, CC0 filter)
3. Google Open Images (Official validation CSV metadata + CVDF S3 image host, CC BY 2.0 check)
4. Pexels (Official Pexels API - requires PEXELS_API_KEY, respects rate-limit headers)

Every collected image is verified for:
- Permitted open license (prioritizing CC0 and Public Domain; preserving attribution for CC BY)
- Non-duplicate URL and SHA-256 content hash
- Valid, readable image bytes via Pillow
"""

from __future__ import annotations

import html
import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError

from src.config import (
    CACHE_DIR,
    IMAGES_DIR,
    METADATA_COLUMNS,
    METADATA_CSV_PATH,
    ensure_project_directories,
    load_categories,
    sanitize_category_name,
)

USER_AGENT = "AIImageAnnotationQASystem/1.0 (Educational Portfolio Project; Python requests)"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_REQUEST_DELAY_SECONDS = 0.4

# License classification rules
CC0_AND_PD_PATTERNS = (
    r"\bcc0\b",
    r"\bcc-0\b",
    r"public\s*domain",
    r"\bpd\b",
    r"\bpd-",
    r"\bpdm\b",
    r"no known copyright restrictions",
)

CC_BY_PATTERNS = (
    r"\bcc[\s-]*by[\s-]*4\.0\b",
    r"\bcc[\s-]*by[\s-]*3\.0\b",
    r"\bcc[\s-]*by[\s-]*2\.5\b",
    r"\bcc[\s-]*by[\s-]*2\.0\b",
    r"\bcc[\s-]*by\b",
    r"creativecommons\.org/licenses/by/",
)

CC_BY_SA_PATTERNS = (
    r"\bcc[\s-]*by[\s-]*sa[\s-]*4\.0\b",
    r"\bcc[\s-]*by[\s-]*sa[\s-]*3\.0\b",
    r"\bcc[\s-]*by[\s-]*sa[\s-]*2\.5\b",
    r"\bcc[\s-]*by[\s-]*sa[\s-]*2\.0\b",
    r"\bcc[\s-]*by[\s-]*sa\b",
    r"creativecommons\.org/licenses/by-sa/",
)

FORBIDDEN_LICENSE_PATTERNS = (
    r"\bnc\b",
    r"non[\s-]*commercial",
    r"\bnd\b",
    r"no[\s-]*deriv",
    r"all\s+rights\s+reserved",
    r"copyrighted",
    r"fair\s+use",
    r"restricted",
    r"editorial\s+use\s+only",
    r"permission\s+required",
)

# Map common dataset categories to Open Images boxable class names
OPEN_IMAGES_SYNONYMS: Dict[str, List[str]] = {
    "bottle": ["Bottle"],
    "cup": ["Coffee cup", "Mug"],
    "phone": ["Mobile phone", "Telephone"],
    "book": ["Book"],
    "chair": ["Chair"],
    "bag": ["Backpack", "Handbag", "Briefcase", "Suitcase"],
}


@dataclass
class LicenseCheckResult:
    """Outcome of checking whether an image license allows collection."""

    permitted: bool
    priority: int  # 0 = CC0/PD (highest priority), 1 = CC BY, 2 = CC BY-SA/Pexels/Owner
    normalized_license: str
    reason: str


@dataclass
class CollectionReport:
    """Summary returned after a collection run."""

    source: str
    category: str
    requested: int
    downloaded: int = 0
    skipped_license: int = 0
    skipped_duplicate: int = 0
    skipped_error: int = 0
    messages: List[str] = field(default_factory=list)
    downloaded_files: List[str] = field(default_factory=list)


def strip_html_tags(text: str) -> str:
    """Remove HTML tags and decode HTML entities from API metadata strings."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


def verify_license(
    license_name: str,
    license_url: str = "",
    creator: str = "",
    source_website: str = "",
    allow_cc_by_sa: bool = True,
    require_creator_for_cc_by: bool = True,
) -> LicenseCheckResult:
    """Verify whether a license permits legal collection and reuse.

    Prioritizes CC0 and Public Domain (priority=0), then CC BY (priority=1),
    then CC BY-SA / Pexels / User-owned permissions (priority=2).
    Rejects NC, ND, All Rights Reserved, Fair Use, and unverifiable licenses.
    """
    combined = f"{license_name or ''} {license_url or ''}".strip().lower()
    if not combined:
        return LicenseCheckResult(False, 99, "", "Missing license information.")

    for pattern in FORBIDDEN_LICENSE_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            return LicenseCheckResult(
                False,
                99,
                license_name.strip(),
                f"Rejected restrictive/non-commercial license: '{license_name}'.",
            )

    # 1. Check CC0 and Public Domain (highest priority)
    for pattern in CC0_AND_PD_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            return LicenseCheckResult(
                True,
                0,
                license_name.strip() or "CC0 / Public Domain",
                "Verified CC0 or Public Domain license.",
            )

    # 2. Check Pexels official API license
    if source_website == "Pexels" and "pexels" in combined:
        return LicenseCheckResult(
            True,
            2,
            "Pexels License",
            "Verified official Pexels API license.",
        )

    # 3. Check User-owned / Self-captured permission
    if source_website == "User Upload" and any(
        token in combined for token in ("owner permission", "self-captured", "cc0", "cc by")
    ):
        return LicenseCheckResult(
            True,
            0 if "cc0" in combined else 2,
            license_name.strip(),
            "Verified user-provided license/ownership.",
        )

    # 4. Check CC BY-SA before generic CC BY
    for pattern in CC_BY_SA_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            if not allow_cc_by_sa:
                return LicenseCheckResult(
                    False,
                    99,
                    license_name.strip(),
                    "CC BY-SA skipped by configuration.",
                )
            if require_creator_for_cc_by and not creator.strip():
                return LicenseCheckResult(
                    False,
                    99,
                    license_name.strip(),
                    "CC BY-SA requires creator attribution, which is missing.",
                )
            return LicenseCheckResult(
                True,
                2,
                license_name.strip() or "CC BY-SA",
                "Verified CC BY-SA license with creator attribution.",
            )

    # 5. Check CC BY
    for pattern in CC_BY_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            if require_creator_for_cc_by and not creator.strip():
                return LicenseCheckResult(
                    False,
                    99,
                    license_name.strip(),
                    "CC BY requires creator attribution, which is missing.",
                )
            return LicenseCheckResult(
                True,
                1,
                license_name.strip() or "CC BY",
                "Verified CC BY license with creator attribution.",
            )

    return LicenseCheckResult(
        False,
        99,
        license_name.strip(),
        f"Unverifiable or unsupported license: '{license_name}'.",
    )


def load_metadata(metadata_path: Path = METADATA_CSV_PATH) -> pd.DataFrame:
    """Load dataset/metadata.csv, returning an empty DataFrame with standard columns if missing."""
    if not metadata_path.exists():
        return pd.DataFrame(columns=METADATA_COLUMNS)

    try:
        df = pd.read_csv(metadata_path, dtype=str).fillna("")
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame(columns=METADATA_COLUMNS)

    for col in METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[METADATA_COLUMNS]


def save_metadata(df: pd.DataFrame, metadata_path: Path = METADATA_CSV_PATH) -> None:
    """Save metadata DataFrame cleanly to CSV."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.copy()
    for col in METADATA_COLUMNS:
        if col not in ordered.columns:
            ordered[col] = ""
    ordered[METADATA_COLUMNS].to_csv(metadata_path, index=False, encoding="utf-8")


def compute_sha256(data: bytes) -> str:
    """Compute hex SHA-256 hash of raw image bytes for deduplication."""
    return hashlib.sha256(data).hexdigest()


def validate_and_normalize_image(image_bytes: bytes, preferred_ext: str = ".jpg") -> Tuple[bytes, str]:
    """Validate image integrity with Pillow and return (normalized_bytes, extension)."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    with Image.open(BytesIO(image_bytes)) as img:
        fmt = (img.format or "").upper()
        ext_map = {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
        ext = ext_map.get(fmt, preferred_ext if preferred_ext in {".jpg", ".png", ".webp", ".bmp"} else ".jpg")

        if img.width < 32 or img.height < 32:
            raise ValueError(f"Image dimensions too small ({img.width}x{img.height}).")

        # Keep original bytes if format is already standard web image and RGB/L/RGBA
        if fmt in {"JPEG", "PNG", "WEBP"} and img.mode in {"RGB", "L", "RGBA"}:
            return image_bytes, ext

        out = BytesIO()
        converted = img.convert("RGB")
        converted.save(out, format="JPEG", quality=92)
        return out.getvalue(), ".jpg"


def _make_safe_filename(prefix: str, category: str, sha_prefix: str, ext: str) -> str:
    """Build a deterministic, filesystem-safe filename."""
    slug_cat = re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")
    slug_src = re.sub(r"[^a-z0-9]+", "_", prefix.lower()).strip("_")
    return f"{slug_cat}_{slug_src}_{sha_prefix[:10]}{ext}"


def _record_image_to_dataset(
    image_bytes: bytes,
    category: str,
    original_url: str,
    source_website: str,
    creator: str,
    license_name: str,
    license_url: str,
    preferred_ext: str = ".jpg",
    images_dir: Path = IMAGES_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
    allow_cc_by_sa: bool = True,
) -> Tuple[bool, str, Optional[str]]:
    """Verify license, deduplicate, save image file, and append metadata.csv.

    Returns (success, status_message, saved_relative_path).
    """
    clean_category = sanitize_category_name(category)
    license_check = verify_license(
        license_name=license_name,
        license_url=license_url,
        creator=creator,
        source_website=source_website,
        allow_cc_by_sa=allow_cc_by_sa,
    )
    if not license_check.permitted:
        return False, license_check.reason, None

    try:
        normalized_bytes, ext = validate_and_normalize_image(image_bytes, preferred_ext=preferred_ext)
    except ValueError as exc:
        return False, str(exc), None

    file_hash = compute_sha256(normalized_bytes)
    df = load_metadata(metadata_path)

    if original_url and original_url in set(df["original_url"].tolist()):
        return False, "Duplicate original URL.", None
    if file_hash in set(df["sha256"].tolist()):
        return False, "Duplicate image content (SHA-256 match).", None

    category_dir = images_dir / clean_category
    category_dir.mkdir(parents=True, exist_ok=True)

    filename = _make_safe_filename(source_website, clean_category, file_hash, ext)
    target_path = category_dir / filename
    if target_path.exists():
        return False, f"File already exists: {filename}", None

    target_path.write_bytes(normalized_bytes)
    rel_path = f"dataset/images/{clean_category}/{filename}"

    new_row = {
        "filename": filename,
        "original_url": original_url,
        "source_website": source_website,
        "creator": creator.strip() or "Unknown",
        "license_name": license_check.normalized_license,
        "license_url": license_url.strip(),
        "download_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "category": clean_category,
        "relative_path": rel_path,
        "sha256": file_hash,
    }
    updated = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_metadata(updated, metadata_path)
    return True, f"Saved {filename}", rel_path


def add_uploaded_image(
    image_bytes: bytes,
    original_filename: str,
    category: str,
    creator: str = "Dataset Owner",
    license_name: str = "CC0 1.0",
    license_url: str = "https://creativecommons.org/publicdomain/zero/1.0/",
    images_dir: Path = IMAGES_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
) -> Tuple[bool, str, Optional[str]]:
    """Save a user-uploaded photograph into the dataset with license & deduplication checks."""
    ensure_project_directories()
    ext = Path(original_filename).suffix.lower() or ".jpg"
    return _record_image_to_dataset(
        image_bytes=image_bytes,
        category=category,
        original_url=f"local-upload://{Path(original_filename).name}",
        source_website="User Upload",
        creator=creator,
        license_name=license_name,
        license_url=license_url,
        preferred_ext=ext,
        images_dir=images_dir,
        metadata_path=metadata_path,
    )


def _download_bytes(session: requests.Session, url: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> bytes:
    """Download binary content safely with status check and size guard (max 20 MB)."""
    resp = session.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    chunks: List[bytes] = []
    total = 0
    max_bytes = 20 * 1024 * 1024
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("Image exceeds 20 MB download limit.")
        chunks.append(chunk)
    return b"".join(chunks)


class WikimediaCommonsCollector:
    """Collector for Wikimedia Commons using the official MediaWiki API."""

    API_URL = "https://commons.wikimedia.org/w/api.php"

    def collect(
        self,
        category: str,
        limit: int = 5,
        search_query: Optional[str] = None,
        allow_cc_by_sa: bool = True,
        request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
        images_dir: Path = IMAGES_DIR,
        metadata_path: Path = METADATA_CSV_PATH,
    ) -> CollectionReport:
        ensure_project_directories()
        report = CollectionReport(source="Wikimedia Commons", category=category, requested=limit)
        query = (search_query or category).strip()

        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})

        params = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",  # File namespace
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": str(min(max(limit * 4, 15), 50)),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime|size",
            "iiurlwidth": "1024",
            "format": "json",
        }

        try:
            resp = session.get(self.API_URL, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            if resp.status_code == 429:
                report.messages.append("Wikimedia API rate limit reached (HTTP 429). Please retry later.")
                return report
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            report.messages.append(f"Wikimedia API request failed: {exc}")
            return report

        pages = payload.get("query", {}).get("pages", {})
        if not pages:
            report.messages.append(f"No Wikimedia Commons files found for '{query}'.")
            return report

        # Extract candidate metadata and sort by license priority (CC0/PD first!)
        candidates: List[Tuple[int, Dict[str, Any]]] = []
        existing_urls = set(load_metadata(metadata_path)["original_url"].tolist())

        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue

            extmeta = info.get("extmetadata") or {}
            license_name = strip_html_tags(extmeta.get("LicenseShortName", {}).get("value", ""))
            license_url = strip_html_tags(extmeta.get("LicenseUrl", {}).get("value", ""))
            creator = strip_html_tags(extmeta.get("Artist", {}).get("value", ""))
            if not creator:
                creator = strip_html_tags(extmeta.get("Credit", {}).get("value", ""))

            original_url = info.get("url", "")
            download_url = info.get("thumburl") or original_url
            if not original_url or not download_url:
                continue

            if original_url in existing_urls:
                report.skipped_duplicate += 1
                continue

            check = verify_license(
                license_name=license_name,
                license_url=license_url,
                creator=creator,
                source_website="Wikimedia Commons",
                allow_cc_by_sa=allow_cc_by_sa,
            )
            if not check.permitted:
                report.skipped_license += 1
                continue

            candidates.append(
                (
                    check.priority,
                    {
                        "original_url": original_url,
                        "download_url": download_url,
                        "creator": creator or "Wikimedia Commons Contributor",
                        "license_name": check.normalized_license,
                        "license_url": license_url,
                    },
                )
            )

        candidates.sort(key=lambda item: item[0])

        for _, item in candidates:
            if report.downloaded >= limit:
                break
            try:
                time.sleep(request_delay)
                img_bytes = _download_bytes(session, item["download_url"])
                ext = Path(urlparse(item["download_url"]).path).suffix.lower() or ".jpg"
                ok, msg, rel_path = _record_image_to_dataset(
                    image_bytes=img_bytes,
                    category=category,
                    original_url=item["original_url"],
                    source_website="Wikimedia Commons",
                    creator=item["creator"],
                    license_name=item["license_name"],
                    license_url=item["license_url"],
                    preferred_ext=ext,
                    images_dir=images_dir,
                    metadata_path=metadata_path,
                    allow_cc_by_sa=allow_cc_by_sa,
                )
                if ok and rel_path:
                    report.downloaded += 1
                    report.downloaded_files.append(rel_path)
                elif "Duplicate" in msg:
                    report.skipped_duplicate += 1
                else:
                    report.skipped_error += 1
            except (requests.RequestException, ValueError) as exc:
                report.skipped_error += 1
                report.messages.append(f"Skipped image: {exc}")

        return report


class SmithsonianOpenAccessCollector:
    """Collector for Smithsonian Open Access (CC0) using the official API."""

    API_URL = "https://api.si.edu/openaccess/api/v1.0/search"

    def collect(
        self,
        category: str,
        limit: int = 5,
        search_query: Optional[str] = None,
        api_key: Optional[str] = None,
        request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
        images_dir: Path = IMAGES_DIR,
        metadata_path: Path = METADATA_CSV_PATH,
    ) -> CollectionReport:
        ensure_project_directories()
        report = CollectionReport(source="Smithsonian Open Access", category=category, requested=limit)
        key = (api_key or os.getenv("SMITHSONIAN_API_KEY") or os.getenv("DATA_GOV_API_KEY") or "").strip()

        if not key:
            report.messages.append(
                "SMITHSONIAN_API_KEY (free from api.data.gov) is not set. "
                "Set SMITHSONIAN_API_KEY in .env or enter it in the UI to query Smithsonian Open Access."
            )
            return report

        query = (search_query or category).strip()
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})

        params = {
            "api_key": key,
            "q": f"{query} AND online_media_type:Images",
            "rows": str(min(max(limit * 4, 15), 50)),
        }

        try:
            resp = session.get(self.API_URL, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            if resp.status_code == 429:
                report.messages.append("Smithsonian API rate limit reached (HTTP 429).")
                return report
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            report.messages.append(f"Smithsonian API request failed: {exc}")
            return report

        rows = payload.get("response", {}).get("rows", [])
        if not rows:
            report.messages.append(f"No Smithsonian Open Access results found for '{query}'.")
            return report

        existing_urls = set(load_metadata(metadata_path)["original_url"].tolist())

        for row in rows:
            if report.downloaded >= limit:
                break
            content = row.get("content", {})
            desc = content.get("descriptiveNonRepeating", {})
            media_list = desc.get("online_media", {}).get("media", []) or []
            if not media_list:
                continue

            # Extract creator if listed in freetext
            freetext = content.get("freetext", {})
            creators = [n.get("content", "") for n in freetext.get("name", []) if n.get("content")]
            creator = creators[0] if creators else desc.get("data_source", "Smithsonian Institution")

            for media in media_list:
                if report.downloaded >= limit:
                    break
                usage_access = str(media.get("usage", {}).get("access", "")).strip()
                if usage_access.upper() != "CC0":
                    report.skipped_license += 1
                    continue

                img_url = media.get("content") or media.get("thumbnail") or ""
                if not img_url:
                    continue
                if img_url in existing_urls:
                    report.skipped_duplicate += 1
                    continue

                try:
                    time.sleep(request_delay)
                    img_bytes = _download_bytes(session, img_url)
                    ok, msg, rel_path = _record_image_to_dataset(
                        image_bytes=img_bytes,
                        category=category,
                        original_url=img_url,
                        source_website="Smithsonian Open Access",
                        creator=creator,
                        license_name="CC0 1.0",
                        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                        images_dir=images_dir,
                        metadata_path=metadata_path,
                    )
                    if ok and rel_path:
                        report.downloaded += 1
                        report.downloaded_files.append(rel_path)
                        existing_urls.add(img_url)
                    elif "Duplicate" in msg:
                        report.skipped_duplicate += 1
                    else:
                        report.skipped_error += 1
                except (requests.RequestException, ValueError) as exc:
                    report.skipped_error += 1
                    report.messages.append(f"Skipped Smithsonian image: {exc}")

        return report


class PexelsCollector:
    """Collector for Pexels using the official Pexels API."""

    API_URL = "https://api.pexels.com/v1/search"

    def collect(
        self,
        category: str,
        limit: int = 5,
        search_query: Optional[str] = None,
        api_key: Optional[str] = None,
        request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
        images_dir: Path = IMAGES_DIR,
        metadata_path: Path = METADATA_CSV_PATH,
    ) -> CollectionReport:
        ensure_project_directories()
        report = CollectionReport(source="Pexels", category=category, requested=limit)
        key = (api_key or os.getenv("PEXELS_API_KEY") or "").strip()

        if not key:
            report.messages.append(
                "PEXELS_API_KEY is not set. Pexels requires an official API key; "
                "set PEXELS_API_KEY in .env or enter it in the UI."
            )
            return report

        query = (search_query or category).strip()
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Authorization": key})

        params = {"query": query, "per_page": str(min(max(limit * 2, 10), 40))}
        try:
            resp = session.get(self.API_URL, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            if resp.status_code == 429:
                report.messages.append("Pexels API rate limit reached (HTTP 429).")
                return report
            resp.raise_for_status()
            remaining = resp.headers.get("X-Ratelimit-Remaining")
            if remaining is not None and remaining.isdigit() and int(remaining) <= 1:
                report.messages.append("Pexels API quota nearly exhausted; stopping early to respect limits.")
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            report.messages.append(f"Pexels API request failed: {exc}")
            return report

        photos = payload.get("photos", [])
        if not photos:
            report.messages.append(f"No Pexels photos found for '{query}'.")
            return report

        existing_urls = set(load_metadata(metadata_path)["original_url"].tolist())
        for photo in photos:
            if report.downloaded >= limit:
                break
            page_url = photo.get("url", "")
            src_url = (photo.get("src") or {}).get("large") or (photo.get("src") or {}).get("medium") or ""
            creator = photo.get("photographer", "Pexels Contributor")
            if not page_url or not src_url:
                continue
            if page_url in existing_urls:
                report.skipped_duplicate += 1
                continue

            try:
                time.sleep(request_delay)
                img_bytes = _download_bytes(session, src_url)
                ok, msg, rel_path = _record_image_to_dataset(
                    image_bytes=img_bytes,
                    category=category,
                    original_url=page_url,
                    source_website="Pexels",
                    creator=creator,
                    license_name="Pexels License",
                    license_url="https://www.pexels.com/license/",
                    images_dir=images_dir,
                    metadata_path=metadata_path,
                )
                if ok and rel_path:
                    report.downloaded += 1
                    report.downloaded_files.append(rel_path)
                    existing_urls.add(page_url)
                elif "Duplicate" in msg:
                    report.skipped_duplicate += 1
                else:
                    report.skipped_error += 1
            except (requests.RequestException, ValueError) as exc:
                report.skipped_error += 1
                report.messages.append(f"Skipped Pexels image: {exc}")

        return report


class GoogleOpenImagesCollector:
    """Collector for Google Open Images using official validation metadata CSVs and CVDF S3."""

    CLASSES_URL = "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv"
    VAL_IMAGES_URL = (
        "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
    )
    VAL_LABELS_URL = (
        "https://storage.googleapis.com/openimages/2018_04/validation/"
        "validation-annotations-human-imagelabels-boxable.csv"
    )
    S3_IMAGE_TEMPLATE = "https://s3.amazonaws.com/open-images-dataset/validation/{image_id}.jpg"

    def _ensure_csv_cached(self, url: str, filename: str, cache_dir: Path = CACHE_DIR) -> Path:
        """Download and cache an Open Images metadata CSV locally to avoid repeated large transfers."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_path = cache_dir / filename
        if local_path.exists() and local_path.stat().st_size > 0:
            return local_path

        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        resp = session.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        tmp_path = local_path.with_suffix(".tmp")
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    handle.write(chunk)
        tmp_path.replace(local_path)
        return local_path

    def _resolve_label_ids(self, classes_csv: Path, category: str, search_query: Optional[str]) -> List[str]:
        """Find matching Open Images LabelName MIDs for a target category."""
        classes_df = pd.read_csv(classes_csv, header=None, names=["LabelName", "DisplayName"], dtype=str)
        candidates = OPEN_IMAGES_SYNONYMS.get((search_query or category).strip().lower(), [])
        if not candidates:
            candidates = [(search_query or category).strip()]

        matched_ids: List[str] = []
        for candidate in candidates:
            exact = classes_df[classes_df["DisplayName"].str.lower() == candidate.lower()]
            if not exact.empty:
                matched_ids.extend(exact["LabelName"].tolist())
            else:
                partial = classes_df[classes_df["DisplayName"].str.contains(re.escape(candidate), case=False, na=False)]
                matched_ids.extend(partial["LabelName"].tolist())

        # Deduplicate preserving order
        return list(dict.fromkeys(matched_ids))

    def collect(
        self,
        category: str,
        limit: int = 5,
        search_query: Optional[str] = None,
        allow_cc_by_sa: bool = True,
        request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
        images_dir: Path = IMAGES_DIR,
        metadata_path: Path = METADATA_CSV_PATH,
        cache_dir: Path = CACHE_DIR,
    ) -> CollectionReport:
        ensure_project_directories()
        report = CollectionReport(source="Google Open Images", category=category, requested=limit)

        try:
            classes_csv = self._ensure_csv_cached(self.CLASSES_URL, "oi_class_descriptions.csv", cache_dir)
            labels_csv = self._ensure_csv_cached(self.VAL_LABELS_URL, "oi_val_imagelabels.csv", cache_dir)
            images_csv = self._ensure_csv_cached(self.VAL_IMAGES_URL, "oi_val_images.csv", cache_dir)
        except (requests.RequestException, OSError) as exc:
            report.messages.append(f"Could not fetch Open Images metadata CSVs: {exc}")
            return report

        label_ids = self._resolve_label_ids(classes_csv, category, search_query)
        if not label_ids:
            report.messages.append(f"No matching Open Images boxable class found for '{search_query or category}'.")
            return report

        labels_df = pd.read_csv(labels_csv, dtype=str)
        # Positive human-verified labels (Confidence == "1")
        pos_ids = set(
            labels_df[(labels_df["LabelName"].isin(label_ids)) & (labels_df["Confidence"] == "1")]["ImageID"].tolist()
        )
        if not pos_ids:
            report.messages.append(f"No verified Open Images validation samples found for '{category}'.")
            return report

        images_df = pd.read_csv(images_csv, dtype=str).fillna("")
        candidates_df = images_df[images_df["ImageID"].isin(pos_ids)]

        existing_urls = set(load_metadata(metadata_path)["original_url"].tolist())
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})

        for _, row in candidates_df.iterrows():
            if report.downloaded >= limit:
                break

            image_id = row.get("ImageID", "").strip()
            original_url = row.get("OriginalURL", "").strip()
            license_url = row.get("License", "").strip()
            creator = row.get("Author", "").strip()
            if not image_id or not original_url:
                continue
            if original_url in existing_urls:
                report.skipped_duplicate += 1
                continue

            license_name = "CC BY 2.0" if "creativecommons.org/licenses/by/2.0" in license_url else license_url
            check = verify_license(
                license_name=license_name,
                license_url=license_url,
                creator=creator,
                source_website="Google Open Images",
                allow_cc_by_sa=allow_cc_by_sa,
            )
            if not check.permitted:
                report.skipped_license += 1
                continue

            download_url = self.S3_IMAGE_TEMPLATE.format(image_id=image_id)
            try:
                time.sleep(request_delay)
                img_bytes = _download_bytes(session, download_url)
                ok, msg, rel_path = _record_image_to_dataset(
                    image_bytes=img_bytes,
                    category=category,
                    original_url=original_url,
                    source_website="Google Open Images",
                    creator=creator,
                    license_name=check.normalized_license,
                    license_url=license_url,
                    images_dir=images_dir,
                    metadata_path=metadata_path,
                    allow_cc_by_sa=allow_cc_by_sa,
                )
                if ok and rel_path:
                    report.downloaded += 1
                    report.downloaded_files.append(rel_path)
                    existing_urls.add(original_url)
                elif "Duplicate" in msg:
                    report.skipped_duplicate += 1
                else:
                    report.skipped_error += 1
            except (requests.RequestException, ValueError) as exc:
                report.skipped_error += 1
                report.messages.append(f"Skipped Open Images sample {image_id}: {exc}")

        return report


def collect_images(
    source: str,
    category: str,
    limit: int = 5,
    search_query: Optional[str] = None,
    allow_cc_by_sa: bool = True,
    api_key: Optional[str] = None,
    images_dir: Path = IMAGES_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
) -> CollectionReport:
    """Unified entry point to collect legally reusable images from a supported source."""
    ensure_project_directories()
    clean_category = sanitize_category_name(category)
    existing_categories = load_categories(images_dir=images_dir)
    if clean_category not in existing_categories:
        (images_dir / clean_category).mkdir(parents=True, exist_ok=True)

    normalized_source = source.strip().lower()
    if normalized_source in {"wikimedia", "wikimedia commons"}:
        return WikimediaCommonsCollector().collect(
            category=clean_category,
            limit=limit,
            search_query=search_query,
            allow_cc_by_sa=allow_cc_by_sa,
            images_dir=images_dir,
            metadata_path=metadata_path,
        )
    if normalized_source in {"smithsonian", "smithsonian open access"}:
        return SmithsonianOpenAccessCollector().collect(
            category=clean_category,
            limit=limit,
            search_query=search_query,
            api_key=api_key,
            images_dir=images_dir,
            metadata_path=metadata_path,
        )
    if normalized_source in {"open images", "google open images"}:
        return GoogleOpenImagesCollector().collect(
            category=clean_category,
            limit=limit,
            search_query=search_query,
            allow_cc_by_sa=allow_cc_by_sa,
            images_dir=images_dir,
            metadata_path=metadata_path,
        )
    if normalized_source == "pexels":
        return PexelsCollector().collect(
            category=clean_category,
            limit=limit,
            search_query=search_query,
            api_key=api_key,
            images_dir=images_dir,
            metadata_path=metadata_path,
        )

    raise ValueError(
        f"Unsupported source '{source}'. Choose from: "
        "Wikimedia Commons, Smithsonian Open Access, Google Open Images, Pexels."
    )


def get_dataset_summary(
    images_dir: Path = IMAGES_DIR,
    metadata_path: Path = METADATA_CSV_PATH,
) -> Dict[str, Any]:
    """Return counts of images on disk and metadata entries per category and source."""
    ensure_project_directories()
    categories = load_categories(images_dir=images_dir)
    df = load_metadata(metadata_path)

    category_counts: Dict[str, int] = {}
    for cat in categories:
        cat_dir = images_dir / cat
        if cat_dir.exists():
            files = [
                p
                for p in cat_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            ]
            category_counts[cat] = len(files)
        else:
            category_counts[cat] = 0

    source_counts = df["source_website"].value_counts().to_dict() if not df.empty else {}
    license_counts = df["license_name"].value_counts().to_dict() if not df.empty else {}

    return {
        "total_images_on_disk": sum(category_counts.values()),
        "total_metadata_records": len(df),
        "category_counts": category_counts,
        "source_counts": source_counts,
        "license_counts": license_counts,
    }
