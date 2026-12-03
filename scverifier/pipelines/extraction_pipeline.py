"""Stateless extraction pipeline"""

import logging
import traceback
from pathlib import Path
from typing import List, Union

from scverifier.config.settings import Config
from scverifier.core.extraction.proposition_extractor import PropositionExtractor
from scverifier.core.knowledge.knowledge_base import KnowledgeBase
from scverifier.data.corpus_loader import load_corpus_file
from scverifier.data.file_loader import FileLoader
from scverifier.data.local_paper_processor import LocalPaperProcessor

logger = logging.getLogger()

# Papers per extraction batch when processing a corpus JSONL file.
# The knowledge base is saved after every batch so interrupted runs can resume.
CORPUS_BATCH_SIZE = 50


# TODO: change FileLoader to handle Path objects
class ExtractionPipeline:
    def __init__(
        self,
        arg_path: Union[Path, List[Path], str],
        skip_evaluation: bool = False,
        limit: int | None = None,
    ):
        """Initialize the extraction pipeline.

        Args:
            arg_path: Path (or list of paths) to file(s) or folder(s) to process
            skip_evaluation: If True, skip LLM quality evaluation of propositions
                (faster, all propositions accepted)
            limit: If set, process only the first N papers of each corpus JSONL file
        """
        if isinstance(arg_path, (list, tuple)):
            self._paths = [Path(p) for p in arg_path]
        else:
            self._paths = [Path(arg_path)]
        self._skip_evaluation = skip_evaluation
        self._limit = limit

    def __call__(self):
        """Call the instance to run the pipeline."""
        print("\n" + "=" * 70)
        print(" EXTRACTION PIPELINE")
        print("=" * 70)

        print("\n Initializing components...")
        self._init_components()
        print("\n Loading existing knowledge base...")
        self._start_kb()

        for path in self._paths:
            print(f"\n Processing: {path}")
            if path.is_dir():
                self.process_folder(path)
            elif path.suffix.lower() == ".jsonl":
                self.process_corpus_file(path)
            else:
                self.process_file(path)

        print(f"\n{'=' * 70}")
        print(" Saving knowledge base...")
        self.kb.save()

        print(f"\n{'=' * 70}")
        print(" FINAL STATISTICS")
        print("=" * 70)
        self.kb.print_statistics()

        print(f"\n{'=' * 70}")
        print(" Extraction pipeline complete!")
        print(f" Knowledge base saved to: {Config.DB_NAME}")
        print("=" * 70 + "\n")

    def _init_components(self):
        self.kb = KnowledgeBase()
        self.extractor = PropositionExtractor(skip_evaluation=self._skip_evaluation)
        self.local_paper_processor = LocalPaperProcessor()

    def process_file(self, file_path: str | Path):
        file_path = str(file_path.resolve()) if isinstance(file_path, Path) else file_path

        try:
            # Load file
            loader = FileLoader()
            documents = loader.load_file(file_path)

            # Combine all doc content
            content = "\n\n".join(doc.page_content for doc in documents)

            # Extract metadata and create Paper object
            paper = self.local_paper_processor.extract_from_file(file_path, content)

            print(" Paper Info:")
            print(f"\tTitle: {paper.title}")
            print(f"\tID: {paper.id}")
            print(f"\tYear: {paper.year or 'Unknown'}")
            print(f"\tDOI: {paper.doi or 'None'}")
            print(f"\tAuthors: {', '.join(paper.authors) if paper.authors else 'Unknown'}")

            # Check if already processed with propositions
            existing_paper = self.kb.get_paper(paper.id)
            if existing_paper and existing_paper.propositions:
                print(f"Paper already processed with {len(existing_paper.propositions)} propositions")
                quality_props = len(existing_paper.get_quality_propositions())
                print(f"\tQuality propositions: {quality_props}")
                print("\tSkipping re-extraction to preserve existing data...")
                return

            # If paper exists but has no propositions, reprocess it
            if existing_paper:
                print(" Paper exists but has no propositions. Reprocessing...")
                self.kb.delete_paper(paper.id)

            # Extract propositions (use full text if abstract is not available)
            print("\n Extracting propositions...")
            use_full_text = not paper.abstract or len(paper.abstract.strip()) == 0
            if use_full_text and paper.full_text:
                print("\tUsing full text for extraction (no abstract available)")
            self.extractor.extract_from_paper(paper, show_steps=True, use_full_text=use_full_text)

            # Add to knowledge base
            print("\n Adding to knowledge base...")
            self.kb.add_paper(paper, verbose=True)

            # Show statistics
            stats = paper.get_statistics()
            print("\n Extraction complete!")
            print(f"\tTotal propositions: {stats['propositions_total']}")
            print(f"\tQuality propositions: {stats['propositions_quality']}")
            print(f"\tSuccess rate: {stats['success_rate'] * 100:.1f}%")

        except Exception as e:
            print(f" Error processing {file_path}: {e}")
            traceback.print_exc()

    def process_folder(self, folder_path: Path):
        files_to_process = []
        for ext in ["*.pdf", "*.txt", "*.md"]:
            files_to_process.extend(folder_path.glob(ext))

        if not files_to_process:
            print(" No valid files found to process.")
            return

        print(f"\n Found {len(files_to_process)} file(s) to process")

        for file in files_to_process:
            self.process_file(file)

    def process_corpus_file(self, file_path: str | Path):
        """Extract propositions from every paper in a SciFact-style corpus JSONL file.

        The file must contain one JSON object per line with doc_id, title and
        abstract (see scverifier.data.corpus_loader). Papers already present in
        the knowledge base with propositions are skipped, so an interrupted run
        can be resumed by re-running the same command.

        Args:
            file_path: Path to the corpus JSONL file
        """
        file_path = Path(file_path)

        try:
            papers = load_corpus_file(file_path)
        except (ValueError, OSError) as e:
            print(f" Error loading corpus file {file_path}: {e}")
            return

        print(f" Loaded {len(papers)} papers from corpus file")

        if self._limit is not None:
            papers = papers[: self._limit]
            print(f" --limit: processing only the first {len(papers)} paper(s)")

        # Resume support: skip papers already processed with propositions
        pending = []
        for paper in papers:
            existing = self.kb.get_paper(paper.id)
            if existing and existing.propositions:
                continue
            pending.append(paper)

        already_done = len(papers) - len(pending)
        if already_done:
            print(f" Skipping {already_done} paper(s) already in the knowledge base with propositions")
        if not pending:
            print(" Nothing to do: all corpus papers are already processed.")
            return

        total_batches = (len(pending) + CORPUS_BATCH_SIZE - 1) // CORPUS_BATCH_SIZE
        print(f"\n Processing {len(pending)} paper(s) in {total_batches} batch(es) of up to {CORPUS_BATCH_SIZE}")

        for batch_num, start in enumerate(range(0, len(pending), CORPUS_BATCH_SIZE), start=1):
            batch = pending[start : start + CORPUS_BATCH_SIZE]

            print(f"\n Batch {batch_num}/{total_batches}: papers {start + 1}-{start + len(batch)}")

            # Extract propositions from abstracts (corpus papers have no full text)
            self.extractor.extract_from_papers(batch, use_full_text=False)

            # Add to knowledge base
            self.kb.add_papers(batch, verbose=True)

            # Incremental save so interrupted runs can resume from here
            self.kb.save()
            print(f"   Saved knowledge base ({start + len(batch)}/{len(pending)} papers done)")

        # Statistics
        total_props = sum(len(p.propositions) for p in pending)
        print("\n Corpus extraction complete!")
        print(f"\tPapers processed: {len(pending)}")
        print(f"\tTotal propositions: {total_props}")
        if self._skip_evaluation:
            print("\tEvaluation skipped: all propositions accepted")
            print("\t(Use --use-all-propositions when verifying against this KB)")

    def _start_kb(self):
        try:
            self.kb.load()
            print("   Loaded existing knowledge base")
        except FileNotFoundError:
            print("     No existing knowledge base found. Starting fresh.")
        except Exception as e:
            print(f"     Error loading knowledge base: {e}")
            print("   Starting with empty knowledge base.")
