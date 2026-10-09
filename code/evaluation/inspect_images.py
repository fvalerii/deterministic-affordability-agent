"""Print the receipt amounts the vision pipeline assigns to the five blank events.

    .venv/bin/python code/evaluation/inspect_images.py

Uses ``tools.vision.ImageAmountExtractor``, the same extractor ``main.py``
passes into the orchestrator. Results are cached by image SHA-256 so a rerun
does not call the model again.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.evidence import extract_image_amount  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

TARGETS = (
    ("image_01", "event_253"),
    ("image_02", "event_1442"),
    ("image_03", "event_1545"),
    ("image_04", "event_1700"),
    ("image_05", "event_1786"),
)
CACHE_PATH = Path(__file__).resolve().parent / "vision_receipt_cache.json"


def main() -> None:
    load_environment(ROOT)
    dataset = load_dataset(ROOT / "dataset")
    extractor = ImageAmountExtractor(cache_path=CACHE_PATH)
    print(f"extractor={extractor.name} model={extractor.model}")
    print(f"cache={CACHE_PATH.relative_to(ROOT)}")
    for image_id, event_id in TARGETS:
        image = dataset.images[image_id]
        event = dataset.event(event_id)
        extracted = extract_image_amount(
            dataset,
            image_id=image_id,
            event_id=event_id,
            extractor=extractor,
        )
        print(
            f"{image_id} request_id={image.request_id} event_id={event.event_id} "
            f"user_id={event.user_id}"
        )
        print(f"  description={event.description!r} category={event.category}")
        print(
            f"  extracted_amount={extracted.amount} {extracted.currency.value} "
            f"evidence={extracted.evidence_text}"
        )


if __name__ == "__main__":
    main()
