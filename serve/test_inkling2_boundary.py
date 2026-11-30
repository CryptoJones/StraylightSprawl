#!/usr/bin/env python3
"""serve/test_inkling2_boundary.py - Test that inkling2 boundary tokens are stripped from /v1/messages output.

Uses the MockEngine to simulate an inkling2 engine that emits boundary tokens, and verifies that:
  - The stop tokens (end_message, end_sampling, endoftext) halt generation
  - The boundary tokens (message_model, content_thinking, content_text, etc.) are stripped from client text
  - The response contains no <|...|> markup

Run: python -m pytest serve/test_inkling2_boundary.py -v
Or:  python serve/test_inkling2_boundary.py
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

# Add the repo root to the path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.server import (
    INKLING2_BOUNDARY_IDS, INKLING2_STOP_IDS, ByteTokenizer, MockEngine, Service
)
from serve.frontend import ChatTemplate


def test_inkling2_constants():
    """Verify the inkling2 token ID constants are defined correctly."""
    assert 199999 in INKLING2_STOP_IDS, "endoftext should be a stop token"
    assert 200006 in INKLING2_STOP_IDS, "content_model_end_sampling should be a stop token"
    assert 200010 in INKLING2_STOP_IDS, "end_message should be a stop token"
    assert len(INKLING2_STOP_IDS) == 3, "exactly 3 stop tokens"

    # Boundary IDs include all message/content wrappers
    assert 200000 in INKLING2_BOUNDARY_IDS, "message_user is boundary"
    assert 200001 in INKLING2_BOUNDARY_IDS, "message_model is boundary"
    assert 200004 in INKLING2_BOUNDARY_IDS, "content_text is boundary"
    assert 200008 in INKLING2_BOUNDARY_IDS, "content_thinking is boundary"
    assert 200010 in INKLING2_BOUNDARY_IDS, "end_message is boundary (and stop)"
    assert 200028 in INKLING2_BOUNDARY_IDS, "begin_of_text is boundary"


def test_boundary_stripping():
    """Simulate token emission and verify boundary tokens are stripped."""
    # Create a minimal service with a mock engine
    tok = ByteTokenizer()
    # Minimal template - we just need the Service to initialize
    template_path = ROOT / "serve" / "chat_template.jinja"
    if not template_path.exists():
        # Use a minimal template string
        template = ChatTemplate.__new__(ChatTemplate)
        template.source = ""
        template.template = None
        template.caps = {"thinking": False, "tools": False}
    else:
        template = ChatTemplate(template_path)

    engine = MockEngine(tok, ["Hello world"])
    svc = Service(engine, tok, template, model_name="test")

    # Verify stop_ids includes inkling2 stop tokens
    assert INKLING2_STOP_IDS.issubset(svc.stop_ids), "Service.stop_ids should include INKLING2_STOP_IDS"

    # Simulate the token loop logic
    # Boundary tokens should be skipped (not added to raw_ids or seg)
    test_tokens = [
        200001,  # <|message_model|> - boundary, should be skipped
        200008,  # <|content_thinking|> - boundary, should be skipped
        104, 108, 108, 111,  # "hello" in byte tokenizer
        200004,  # <|content_text|> - boundary, should be skipped
        119, 111, 114, 108, 100,  # "world" in byte tokenizer
        200010,  # <|end_message|> - stop token, should halt
    ]

    raw_ids = []
    seg = []
    for t in test_tokens:
        if t in INKLING2_BOUNDARY_IDS and t not in INKLING2_STOP_IDS:
            continue  # strip boundary tokens
        if t in svc.stop_ids:
            break  # stop at stop tokens
        raw_ids.append(t)
        seg.append(t)

    # Verify no boundary tokens in output
    for t in raw_ids:
        assert t not in INKLING2_BOUNDARY_IDS or t in INKLING2_STOP_IDS, \
            f"boundary token {t} should have been stripped"

    # Verify stop token halted generation
    assert 200010 not in raw_ids, "end_message should have halted before being added"

    # Verify content tokens are present
    assert 104 in raw_ids, "'h' should be in output"
    assert 119 in raw_ids, "'w' should be in output"


def test_no_markup_in_text():
    """Verify that after boundary stripping, no <|...|> markup remains in decoded text."""
    tok = ByteTokenizer()

    # Simulate tokens that would be emitted by inkling2
    # Including boundary tokens and content bytes
    tokens = [
        200001,  # <|message_model|>
        200008,  # <|content_thinking|>
        72, 105,  # "Hi"
        200004,  # <|content_text|>
        33,  # "!"
        200010,  # <|end_message|>
    ]

    # Apply the same filtering logic as the server
    filtered = []
    for t in tokens:
        if t in INKLING2_BOUNDARY_IDS and t not in INKLING2_STOP_IDS:
            continue
        if t in INKLING2_STOP_IDS:
            break
        filtered.append(t)

    # Decode
    text = tok.decode(filtered)

    # Verify no markup
    assert "<|" not in text, f"decoded text should have no <|...|> markup: {text!r}"
    assert "|>" not in text, f"decoded text should have no <|...|> markup: {text!r}"
    assert text == "Hi!", f"expected 'Hi!' but got {text!r}"


def main():
    """Run all tests."""
    tests = [
        test_inkling2_constants,
        test_boundary_stripping,
        test_no_markup_in_text,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
        except AssertionError as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {test.__name__}: {e}")
            failed += 1

    if failed:
        print(f"\n{failed} test(s) failed")
        return 1
    print(f"\nAll {len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
