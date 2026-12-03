"""Tests for corpus JSONL support: scverifier.data.corpus_loader and ExtractionPipeline.

These tests do NOT call any LLM or touch a real knowledge base — the pipeline
tests inject fake extractor/KB objects, so the whole file runs offline.

Usage:
    uv run python tests/test_corpus_loader.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scverifier.data.corpus_loader import corpus_entry_to_paper, load_corpus_file
from scverifier.data.models import Paper
from scverifier.pipelines.extraction_pipeline import CORPUS_BATCH_SIZE, ExtractionPipeline


def write_temp_corpus(entries) -> Path:
    """Write corpus entries to a temporary JSONL file and return its path."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    for entry in entries:
        tmp.write(json.dumps(entry) + "\n")
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


class FakeExtractor:
    """Records extract_from_papers calls without calling any LLM."""

    def __init__(self):
        self.calls = []  # list of paper-id lists, one per call

    def extract_from_papers(self, papers, show_steps=False, use_full_text=False):
        self.calls.append([p.id for p in papers])
        for paper in papers:
            paper.chunks = []
            paper.propositions = []  # pretend extraction produced nothing


class FakeKB:
    """In-memory stand-in for KnowledgeBase."""

    def __init__(self, existing=None):
        self.papers = dict(existing or {})  # id -> Paper
        self.added = []
        self.saves = 0

    def get_paper(self, paper_id):
        return self.papers.get(paper_id)

    def add_papers(self, papers, verbose=False):
        for paper in papers:
            self.papers[paper.id] = paper
        self.added.extend(papers)

    def save(self, path=None):
        self.saves += 1

    def print_statistics(self):
        pass


# ======================== corpus_loader tests ========================


def test_corpus_entry_to_paper():
    entry = {"doc_id": 4983, "title": "Some title", "abstract": ["One.", "Two."]}
    paper = corpus_entry_to_paper(entry)
    assert paper.id == "4983"
    assert paper.title == "Some title"
    assert paper.abstract == "One. Two."
    assert paper.source == "corpus"
    assert paper.doi is None

    # Abstract as plain string is kept as-is
    entry_str = {"doc_id": 1, "title": "T", "abstract": "Plain abstract"}
    assert corpus_entry_to_paper(entry_str).abstract == "Plain abstract"

    # Non-string, non-list abstract raises
    try:
        corpus_entry_to_paper({"doc_id": 1, "title": "T", "abstract": 42})
        raise AssertionError("expected ValueError for numeric abstract")
    except ValueError as e:
        assert "abstract" in str(e)

    print("PASS test_corpus_entry_to_paper")


def test_load_corpus_file_ok():
    entries = [
        {"doc_id": 1, "title": "Paper one", "abstract": ["A.", "B."]},
        {"doc_id": 2, "title": "Paper two", "abstract": "Single string abstract."},
        {"doc_id": 3, "title": "Paper three", "abstract": ["C."]},
    ]
    path = write_temp_corpus(entries)

    papers = load_corpus_file(path)
    path.unlink()

    assert len(papers) == 3
    assert [p.id for p in papers] == ["1", "2", "3"]
    assert papers[0].abstract == "A. B."
    assert papers[1].abstract == "Single string abstract."

    print("PASS test_load_corpus_file_ok")


def test_load_corpus_file_skips_blank_lines():
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    tmp.write(json.dumps({"doc_id": 1, "title": "T", "abstract": "A"}) + "\n")
    tmp.write("\n")  # blank line
    tmp.write("   \n")  # whitespace-only line
    tmp.write(json.dumps({"doc_id": 2, "title": "T2", "abstract": "B"}) + "\n")
    tmp.close()

    papers = load_corpus_file(Path(tmp.name))
    Path(tmp.name).unlink()

    assert len(papers) == 2
    print("PASS test_load_corpus_file_skips_blank_lines")


def test_load_corpus_file_missing_key():
    path = write_temp_corpus(
        [
            {"doc_id": 1, "title": "ok", "abstract": "fine"},
            {"doc_id": 2, "title": "no abstract here"},
        ]
    )

    try:
        load_corpus_file(path)
        raise AssertionError("expected ValueError for missing key")
    except ValueError as e:
        assert "2" in str(e)  # line number
        assert "abstract" in str(e)
    finally:
        path.unlink()

    print("PASS test_load_corpus_file_missing_key")


def test_load_corpus_file_invalid_json():
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    tmp.write('{"doc_id": 1, "title": "ok", "abstract": "fine"}\n')
    tmp.write("this is not json\n")
    tmp.close()

    try:
        load_corpus_file(Path(tmp.name))
        raise AssertionError("expected ValueError for invalid JSON")
    except ValueError as e:
        assert "2" in str(e)  # line number
    finally:
        Path(tmp.name).unlink()

    print("PASS test_load_corpus_file_invalid_json")


def test_load_corpus_file_duplicate_ids_keep_first():
    entries = [
        {"doc_id": 7, "title": "First", "abstract": "A"},
        {"doc_id": 7, "title": "Second (dup)", "abstract": "B"},
    ]
    path = write_temp_corpus(entries)

    papers = load_corpus_file(path)
    path.unlink()

    assert len(papers) == 1
    assert papers[0].title == "First"
    print("PASS test_load_corpus_file_duplicate_ids_keep_first")


# ======================== ExtractionPipeline tests ========================


def test_pipeline_init_accepts_path_str_and_list():
    p1 = ExtractionPipeline(arg_path=Path("a.jsonl"))
    assert p1._paths == [Path("a.jsonl")]

    p2 = ExtractionPipeline(arg_path="a.jsonl")
    assert p2._paths == [Path("a.jsonl")]

    p3 = ExtractionPipeline(arg_path=[Path("a.jsonl"), "b.pdf"], skip_evaluation=True, limit=5)
    assert p3._paths == [Path("a.jsonl"), Path("b.pdf")]
    assert p3._skip_evaluation is True
    assert p3._limit == 5

    print("PASS test_pipeline_init_accepts_path_str_and_list")


def test_pipeline_call_dispatches_jsonl():
    """Regression: pipeline() must work with no arguments (cli.py used to pass one)."""
    corpus_path = write_temp_corpus([{"doc_id": 1, "title": "T", "abstract": "A"}])

    pipeline = ExtractionPipeline(arg_path=corpus_path, skip_evaluation=True)
    dispatched = []
    pipeline._init_components = lambda: None
    pipeline._start_kb = lambda: None
    pipeline.process_corpus_file = lambda p: dispatched.append(Path(p))
    pipeline.kb = FakeKB()

    pipeline()  # no args — this raised TypeError before the fix

    corpus_path.unlink()
    assert dispatched == [corpus_path]
    print("PASS test_pipeline_call_dispatches_jsonl")


def test_process_corpus_file_batches_resume_and_saves():
    """Full process_corpus_file run against fakes: batching, resume, incremental saves."""
    n = CORPUS_BATCH_SIZE + 5  # forces two batches (50 + 5)
    entries = [{"doc_id": i, "title": f"Paper {i}", "abstract": f"Abstract {i}."} for i in range(1, n + 1)]
    corpus_path = write_temp_corpus(entries)

    # Paper "1" already in the KB with propositions -> must be skipped (resume)
    existing = Paper(id="1", doi=None, title="Already done", abstract="A", propositions=[object()])

    pipeline = ExtractionPipeline(arg_path=corpus_path, skip_evaluation=True)
    pipeline.kb = FakeKB(existing={"1": existing})
    pipeline.extractor = FakeExtractor()

    pipeline.process_corpus_file(corpus_path)
    corpus_path.unlink()

    expected = [str(i) for i in range(2, n + 1)]  # all except the pre-existing one
    assert [p.id for p in pipeline.kb.added] == expected
    assert pipeline.extractor.calls == [expected[:CORPUS_BATCH_SIZE], expected[CORPUS_BATCH_SIZE:]]
    assert pipeline.kb.saves == 2  # one incremental save per batch

    print("PASS test_process_corpus_file_batches_resume_and_saves")


def test_process_corpus_file_respects_limit():
    entries = [{"doc_id": i, "title": f"Paper {i}", "abstract": f"Abstract {i}."} for i in range(1, 11)]
    corpus_path = write_temp_corpus(entries)

    pipeline = ExtractionPipeline(arg_path=corpus_path, skip_evaluation=True, limit=3)
    pipeline.kb = FakeKB()
    pipeline.extractor = FakeExtractor()

    pipeline.process_corpus_file(corpus_path)
    corpus_path.unlink()

    assert [p.id for p in pipeline.kb.added] == ["1", "2", "3"]
    assert pipeline.extractor.calls == [["1", "2", "3"]]
    assert pipeline.kb.saves == 1

    print("PASS test_process_corpus_file_respects_limit")


def test_process_corpus_file_nothing_to_do():
    entries = [{"doc_id": 1, "title": "T", "abstract": "A"}]
    corpus_path = write_temp_corpus(entries)

    existing = Paper(id="1", doi=None, title="Done", abstract="A", propositions=[object()])
    pipeline = ExtractionPipeline(arg_path=corpus_path, skip_evaluation=True)
    pipeline.kb = FakeKB(existing={"1": existing})
    pipeline.extractor = FakeExtractor()

    pipeline.process_corpus_file(corpus_path)
    corpus_path.unlink()

    assert pipeline.extractor.calls == []
    assert pipeline.kb.added == []
    assert pipeline.kb.saves == 0  # nothing changed, no save needed

    print("PASS test_process_corpus_file_nothing_to_do")


def test_process_corpus_file_bad_file_does_not_raise():
    pipeline = ExtractionPipeline(arg_path=Path("nonexistent_corpus.jsonl"), skip_evaluation=True)
    pipeline.kb = FakeKB()
    pipeline.extractor = FakeExtractor()

    # Missing file: prints an error, does not raise, does not touch the KB
    pipeline.process_corpus_file(Path("nonexistent_corpus.jsonl"))
    assert pipeline.extractor.calls == []
    assert pipeline.kb.saves == 0

    # Malformed corpus file: same behaviour
    bad_path = write_temp_corpus([{"doc_id": 1, "title": "missing abstract"}])
    pipeline.process_corpus_file(bad_path)
    bad_path.unlink()
    assert pipeline.extractor.calls == []
    assert pipeline.kb.saves == 0

    print("PASS test_process_corpus_file_bad_file_does_not_raise")


def main():
    print("=" * 70)
    print(" CORPUS LOADER + EXTRACTION PIPELINE TESTS")
    print("=" * 70)

    test_corpus_entry_to_paper()
    test_load_corpus_file_ok()
    test_load_corpus_file_skips_blank_lines()
    test_load_corpus_file_missing_key()
    test_load_corpus_file_invalid_json()
    test_load_corpus_file_duplicate_ids_keep_first()
    test_pipeline_init_accepts_path_str_and_list()
    test_pipeline_call_dispatches_jsonl()
    test_process_corpus_file_batches_resume_and_saves()
    test_process_corpus_file_respects_limit()
    test_process_corpus_file_nothing_to_do()
    test_process_corpus_file_bad_file_does_not_raise()

    print("\n" + "=" * 70)
    print(" ALL TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
