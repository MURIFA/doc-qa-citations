from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import fitz

SAMPLE_PAGES: tuple[str, ...] = (
    (
        "Refund and Billing Policy.\n"
        "Standard refunds are eligible within a 30-day window after purchase. "
        "Every refund claim requires the original invoice number. "
        "Approved refunds are processed within 5 to 7 business days."
    ),
    (
        "Onboarding and File Uploads.\n"
        "Standard onboarding completes within 48 hours after account verification. "
        "The maximum PDF upload size is 25 MB per document. "
        "Both standard PDF and PDF/A archival documents are supported."
    ),
    (
        "Security and Audit Logging.\n"
        "All stored documents are encrypted at rest using AES-256 and transmitted over TLS 1.3. "
        "Automated security backups execute daily at 02:00 UTC. "
        "Operational audit logs are retained for 365 days."
    ),
    (
        "API Rate Limits and Support SLA.\n"
        "The production API guarantees a 99.9 percent monthly uptime SLA. "
        "The default rate limit is 120 requests per minute per API key. "
        "Critical incidents receive an initial engineering response within 2 hours."
    ),
)


def create_sample_handbook(output_path: str | Path = "examples/sample_handbook.pdf") -> Path:
    """Create a 4-page sample handbook PDF for local quickstart demos and testing."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    try:
        for page_text in SAMPLE_PAGES:
            page = doc.new_page()
            rect = fitz.Rect(72, 72, 540, 720)
            page.insert_textbox(rect, page_text, fontsize=12)
        doc.save(str(target))
    finally:
        doc.close()

    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a 4-page sample PDF handbook for trying DocCite locally."
    )
    parser.add_argument(
        "--output",
        default="examples/sample_handbook.pdf",
        help="Destination path for the generated PDF (default: examples/sample_handbook.pdf).",
    )
    args = parser.parse_args(argv)
    created = create_sample_handbook(args.output)
    print(f"Created sample PDF: {created}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())