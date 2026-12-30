"""Tests for boilerplate removal in the cleaner."""

from src.ingestion.cleaner import clean_document, remove_boilerplate


def test_boilerplate_line_removed_whole():
    text = "Main content here.\nCookie policy: we use cookies.\nMore content."
    assert remove_boilerplate(text) == "Main content here.\nMore content."


def test_boilerplate_on_last_line_removed():
    text = "Closing paragraph.\n© 2025 AI Futures Project. All rights reserved."
    assert remove_boilerplate(text) == "Closing paragraph."


def test_phrase_inside_sentence_kept():
    text = (
        "By 2027, agents powered by frontier models write most of the code.\n"
        "The lab keeps its privacy policy changes from regulators."
    )
    assert remove_boilerplate(text) == text


def test_clean_document_keeps_lines_separate():
    doc = {
        "content_text": (
            "Intro paragraph.\n"
            "By 2027, agents powered by frontier models write most of the code.\n"
            "Researchers can contact us through the lab.\n"
            "Closing paragraph.\n"
            "© 2025 AI Futures Project. All rights reserved."
        )
    }
    cleaned = clean_document(doc)["content_text"]
    assert cleaned.split("\n") == [
        "Intro paragraph.",
        "By 2027, agents powered by frontier models write most of the code.",
        "Researchers can contact us through the lab.",
        "Closing paragraph.",
    ]
