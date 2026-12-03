"""Load SciFact-style corpus JSONL files into Paper objects.

A corpus file is a JSONL file where each line is a JSON object with:
    - doc_id: int (unique document identifier)
    - title: str
    - abstract: list of sentences (or a plain string)

This is the format used by data/scifact_data/corpus.jsonl,
data/msvec_data/corpus.jsonl and data/healthver_data/corpus.jsonl.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

from scverifier.data.models import Paper

logger = logging.getLogger(__name__)

REQUIRED_KEYS = ("doc_id", "title", "abstract")


def corpus_entry_to_paper(entry: Dict[str, Any]) -> Paper:
    """Convert a corpus entry to a Paper object.

    Mirrors the conversion in scripts/batch_processing/create_corpus_batch_jobs.py:
    the abstract sentence list is joined into a single string and doc_id becomes
    the paper id.

    Args:
        entry: Dictionary with doc_id, title and abstract

    Returns:
        Paper object ready for proposition extraction
    """
    abstract = entry["abstract"]
    if isinstance(abstract, list):
        abstract = " ".join(abstract)
    if not isinstance(abstract, str):
        raise ValueError(f"abstract must be a string or list of strings, got {type(abstract).__name__}")

    return Paper(
        id=str(entry["doc_id"]),
        doi=None,
        title=entry["title"],
        abstract=abstract,
        source="corpus",
    )


def load_corpus_file(path: Union[str, Path]) -> List[Paper]:
    """Load a SciFact-style corpus JSONL file into Paper objects.

    Args:
        path: Path to the corpus JSONL file

    Returns:
        List of Paper objects (one per corpus entry, in file order)

    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If a line is not valid JSON, is not an object, or is
            missing a required key. The error message includes the line number.
    """
    path = Path(path)
    papers: List[Paper] = []
    seen_ids = set()

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_num}: invalid JSON ({e})") from e

            if not isinstance(entry, dict):
                raise ValueError(f"{path}:{line_num}: expected a JSON object, got {type(entry).__name__}")

            missing = [key for key in REQUIRED_KEYS if key not in entry]
            if missing:
                raise ValueError(f"{path}:{line_num}: missing required key(s): {', '.join(missing)}")

            doc_id = str(entry["doc_id"])
            if doc_id in seen_ids:
                logger.warning("Duplicate doc_id '%s' at %s:%d — keeping first occurrence", doc_id, path, line_num)
                continue
            seen_ids.add(doc_id)

            papers.append(corpus_entry_to_paper(entry))

    return papers
