"""Text cleaning and preprocessing."""

import logging
import re

logger = logging.getLogger(__name__)

# Each pattern is matched at the start of a line, and a match drops that whole
# line. Matching anywhere in the text would cut real sentences that merely
# mention these phrases ("agents powered by ...") and join them to the next line.
BOILERPLATE_PATTERNS = [
    r"cookie\s*(policy|consent|notice)",
    r"subscribe\s*to\s*our\s*newsletter",
    r"follow\s*us\s*on",
    r"share\s*this\s*(article|post|page)",
    r"all\s*rights\s*reserved",
    r"terms\s*(of\s*service|and\s*conditions)",
    r"privacy\s*policy",
    r"sign\s*(up|in)\s*(for|to)",
    r"log\s*in\s*to",
    r"click\s*here\s*to",
    r"read\s*more\s*›",
    r"skip\s*to\s*(main\s*)?content",
    r"table\s*of\s*contents",
    r"back\s*to\s*top",
    r"©\s*\d{4}",
    r"powered\s*by",
    r"contact\s*us",
    r"loading\.{0,3}$",
]

NAV_LINE_PATTERNS = [
    r"^(Home|About|Contact|Blog|FAQ|Menu|Search|Login|Sign Up)\s*$",
    r"^(Previous|Next|Back|Forward)\s*(page|article|post)?\s*$",
    r"^\s*[|•·›»←→]\s*$",
    r"^(Share|Tweet|Pin|Email)\s*$",
]


def clean_text(text: str) -> str:
    """Clean and normalize document text."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"&#\d+;", " ", text)
    text = re.sub(r"\u00a0", " ", text)
    text = re.sub(r"[ \t]+", " ", text)

    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if len(line) < 3:
            continue
        is_nav = False
        for pattern in NAV_LINE_PATTERNS:
            if re.match(pattern, line, re.IGNORECASE):
                is_nav = True
                break
        if not is_nav:
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_boilerplate_line(line: str) -> bool:
    stripped = line.strip()
    return any(
        re.match(pattern, stripped, re.IGNORECASE) for pattern in BOILERPLATE_PATTERNS
    )


def remove_boilerplate(text: str) -> str:
    """Remove lines that start with a common boilerplate phrase."""
    return "\n".join(
        line for line in text.split("\n") if not _is_boilerplate_line(line)
    )


def remove_repeated_headers(text: str) -> str:
    """Remove lines that appear multiple times (likely repeated headers/footers)."""
    lines = text.split("\n")
    line_counts: dict[str, int] = {}
    for line in lines:
        stripped = line.strip().lower()
        if len(stripped) > 5:
            line_counts[stripped] = line_counts.get(stripped, 0) + 1

    repeated = {line for line, count in line_counts.items() if count > 2}

    filtered = []
    for line in lines:
        if line.strip().lower() not in repeated:
            filtered.append(line)

    return "\n".join(filtered)


def clean_document(doc: dict) -> dict:
    """Clean a single document."""
    cleaned_text = doc.get("content_text", "")
    cleaned_text = clean_text(cleaned_text)
    cleaned_text = remove_boilerplate(cleaned_text)
    cleaned_text = remove_repeated_headers(cleaned_text)

    return {
        **doc,
        "content_text": cleaned_text,
        "cleaned": True,
    }


def clean_documents(documents: list[dict]) -> list[dict]:
    """Clean all documents."""
    cleaned = []
    for doc in documents:
        cleaned_doc = clean_document(doc)
        if len(cleaned_doc["content_text"]) > 100:
            cleaned.append(cleaned_doc)
        else:
            logger.debug(f"Skipping short document: {doc.get('title', 'unknown')}")

    logger.info(f"Cleaned {len(cleaned)}/{len(documents)} documents")
    return cleaned
