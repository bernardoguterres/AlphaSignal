"""SEC EDGAR filing ingestion module."""

import logging
import re
import time
from datetime import date, datetime
from functools import cached_property
from pathlib import Path

from bs4 import BeautifulSoup
from sec_edgar_downloader import Downloader
from sec_edgar_downloader._constants import DEFAULT_AFTER_DATE
from sec_edgar_downloader._utils import validate_and_parse_date

from alphasignal.ingestion import RawDocument
from alphasignal.ingestion.tables import ExtractedTable, extract_tables

logger = logging.getLogger(__name__)


def edgar_filing_url(cik: str | None, accession_number: str | None) -> str | None:
    """EDGAR filing index page for a filing, e.g.
    https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/0000320193-25-000079-index.htm
    """
    if not cik or not accession_number:
        return None
    nodash = accession_number.replace("-", "")
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nodash}/"
        f"{accession_number}-index.htm"
    )


class EDGARIngester:
    """Downloads and parses SEC EDGAR filings for specified tickers."""

    def __init__(self, config: dict, download_dir: str = "data/edgar_raw"):
        """Initialize EDGAR ingester.

        Args:
            config: Configuration dictionary containing ingestion.edgar settings
            download_dir: Directory to store downloaded filings
        """
        self.config = config
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

        # Get rate limit delay from config
        edgar_config = config.get("ingestion", {}).get("edgar", {})
        self.rate_limit_delay = edgar_config.get("rate_limit_delay", 0.5)

    @cached_property
    def downloader(self) -> Downloader:
        """Created on first use: its constructor requests the SEC's ticker list,
        and the API must also start while the SEC cannot be reached."""
        return Downloader(
            company_name="AlphaSignal",
            email_address="research@alphasignal.com",
            download_folder=str(self.download_dir),
        )

    def fetch_filings(
        self,
        ticker: str,
        filing_types: list[str],
        years_back: int | None = None,
        after: str | date | None = None,
        before: str | date | None = None,
        failures: list[str] | None = None,
    ) -> list[RawDocument]:
        """Download SEC filings for a ticker.

        The relative window starts on January 1 of the year selected by
        years_back. An explicit after date can set a historical window.
        Both bounds are inclusive and apply to the SEC filing date for
        downloaded and cached filings.

        Args:
            ticker: Stock ticker symbol
            filing_types: List of filing types (e.g., ["10-K", "10-Q"])
            years_back: Number of years back from today to fetch. Ignored if
                `after` is given.
            after: Explicit start as a YYYY-MM-DD string, date, or datetime.
                Overrides years_back when set.
            before: Explicit end in the same formats as after. Defaults to today.
            failures: Receives one line per filing type that could not be fetched
                and per filing that had to be left out

        Returns:
            List of RawDocument objects
        """
        if after is None and years_back is None:
            raise ValueError("fetch_filings requires either years_back or after")
        resolved_after = after or f"{datetime.now().year - years_back}-01-01"

        # The library's own default is the day on which it was imported, so a
        # server would never see a filing published after its start.
        before = before or date.today()

        raw_documents = []

        def skip(filing_dir: Path, reason: str) -> None:
            logger.warning(f"Skipping {filing_dir}: {reason}")
            if failures is not None:
                failures.append(f"SEC {filing_type} {filing_dir.name}: {reason}")

        for filing_type in filing_types:
            try:
                logger.info(
                    f"Downloading {filing_type} filings for {ticker}, "
                    f"{resolved_after} to {before}"
                )

                # Download filings
                self.downloader.get(
                    filing_type,
                    ticker,
                    after=resolved_after,
                    before=before,
                    download_details=True,
                )

                # Respect rate limit
                time.sleep(self.rate_limit_delay)

                # Find downloaded filing files
                ticker_dir = (
                    self.download_dir / "sec-edgar-filings" / ticker / filing_type
                )
                if not ticker_dir.exists():
                    logger.warning(f"No filings found for {ticker} {filing_type}")
                    continue

                # Use the same date parsing and defaults as Downloader.get.
                start_date = max(
                    DEFAULT_AFTER_DATE, validate_and_parse_date(resolved_after)
                )
                end_date = validate_and_parse_date(before)

                # Process each filing
                for filing_dir in sorted(ticker_dir.iterdir()):
                    if not filing_dir.is_dir():
                        continue

                    # Find the primary filing document
                    filing_files = (
                        list(filing_dir.glob("primary-document.*"))
                        + list(filing_dir.glob("*.txt"))
                        + list(filing_dir.glob("*.htm*"))
                    )

                    if not filing_files:
                        skip(filing_dir, "no filing document found")
                        continue

                    filing_path = filing_files[0]

                    try:
                        filing_date, period_of_report = self.extract_filing_dates(
                            filing_dir
                        )
                    except ValueError as exc:
                        skip(filing_dir, f"invalid SEC header date: {exc}")
                        continue
                    if filing_date is None:
                        skip(filing_dir, "no FILED AS OF DATE in SEC header")
                        continue
                    if not start_date <= filing_date <= end_date:
                        continue

                    # Parse the filing
                    text = self.parse_filing(filing_path)
                    if not text:
                        skip(filing_dir, "the document has no readable text")
                        continue

                    # Extract sections
                    sections = self.extract_sections(text, filing_type)
                    tables = self.parse_tables(filing_path, filing_type)

                    # Extract metadata from directory name (accession number)
                    accession_number = filing_dir.name

                    cik = self.extract_cik(filing_dir)

                    # Create RawDocument
                    raw_doc = RawDocument(
                        ticker=ticker,
                        doc_type=filing_type,
                        filing_date=filing_date,
                        period_of_report=period_of_report,
                        source="SEC EDGAR",
                        sections=sections,
                        file_path=str(filing_path),
                        accession_number=accession_number,
                        cik=cik,
                        url=edgar_filing_url(cik, accession_number),
                        tables=tables,
                    )
                    raw_documents.append(raw_doc)

                logger.info(
                    f"Fetched {len(raw_documents)} {filing_type} filings for {ticker}"
                )

            except Exception as e:
                logger.error(f"Error fetching {filing_type} filings for {ticker}: {e}")
                if failures is not None:
                    failures.append(f"SEC {filing_type}: {e}")
                # Don't raise, just continue with next filing type
                continue

        return raw_documents

    def extract_filing_dates(self, filing_dir: Path) -> tuple[date, date]:
        """Extract the real filing date and period of report from the SEC SGML header.

        sec-edgar-downloader saves a full-submission.txt alongside the primary
        document, whose header contains lines like:
            CONFORMED PERIOD OF REPORT:    20221231
            FILED AS OF DATE:               20230203

        Args:
            filing_dir: Directory containing the downloaded filing

        Returns:
            Tuple of (filing_date, period_of_report); either is None when the
            header does not state it. A missing period is never replaced by
            the filing date - retrieval uses it to tell fiscal periods apart.
        """
        submission_path = filing_dir / "full-submission.txt"

        if not submission_path.exists():
            logger.warning(f"No full-submission.txt in {filing_dir}")
            return None, None

        try:
            with open(submission_path, "r", encoding="utf-8", errors="ignore") as f:
                header = f.read(4000)  # header appears within the first few KB
        except Exception as e:
            logger.warning(f"Could not read {submission_path}: {e}")
            return None, None

        filed_match = re.search(r"FILED AS OF DATE:\s*(\d{8})", header)
        period_match = re.search(r"CONFORMED PERIOD OF REPORT:\s*(\d{8})", header)

        if not filed_match:
            logger.warning(f"Could not find FILED AS OF DATE in {submission_path}")
            return None, None
        filing_date = datetime.strptime(filed_match.group(1), "%Y%m%d").date()
        period_of_report = (
            datetime.strptime(period_match.group(1), "%Y%m%d").date()
            if period_match
            else None
        )

        return filing_date, period_of_report

    def extract_cik(self, filing_dir: Path) -> str | None:
        """CENTRAL INDEX KEY of the filer from the SEC header, or None."""
        try:
            with open(
                filing_dir / "full-submission.txt",
                "r",
                encoding="utf-8",
                errors="ignore",
            ) as f:
                header = f.read(6000)
        except Exception:
            return None
        m = re.search(r"CENTRAL INDEX KEY:\s*(\d+)", header)
        return str(int(m.group(1))) if m else None

    def parse_filing(self, filing_path: Path) -> str:
        """Parse a SEC filing and extract clean text.

        Args:
            filing_path: Path to filing file (HTML or TXT)

        Returns:
            Cleaned text content, or empty string if parsing fails
        """
        try:
            with open(filing_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Determine file type
            if filing_path.suffix.lower() in [".htm", ".html"]:
                # Parse HTML
                soup = BeautifulSoup(content, "lxml")

                # Remove unwanted tags
                for tag in soup.find_all(["script", "style", "table"]):
                    tag.decompose()

                # Extract text
                text = soup.get_text()

            else:
                # Plain text file - strip SEC header boilerplate
                text = content

                # Remove SEC header (everything before "FORM TYPE:" or "SECURITIES AND EXCHANGE")
                lines = text.split("\n")
                start_idx = 0
                for i, line in enumerate(lines):
                    if re.search(
                        r"(FORM TYPE:|SECURITIES AND EXCHANGE COMMISSION)",
                        line,
                        re.IGNORECASE,
                    ):
                        start_idx = i
                        break
                text = "\n".join(lines[start_idx:])

            # Normalize whitespace
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"\n\s*\n", "\n\n", text)
            text = text.strip()

            # Check minimum length
            if len(text) < 500:
                logger.warning(f"Filing too short after cleaning: {len(text)} chars")
                return ""

            return text

        except Exception as e:
            logger.error(f"Error parsing filing {filing_path}: {e}")
            return ""

    def parse_tables(
        self, filing_path: Path, doc_type: str
    ) -> list[tuple[str, ExtractedTable]]:
        """Numeric tables of an HTML filing with the section each sits in.

        Separate from parse_filing so the prose text (and therefore every
        existing prose chunk id and content hash) is unchanged. A failure
        here never blocks the prose ingest - the filing is kept without
        tables and the error logged.
        """
        if filing_path.suffix.lower() not in (".htm", ".html"):
            return []
        try:
            html = filing_path.read_text(encoding="utf-8", errors="ignore")
            tables, marked = extract_tables(html)
            sections = self.extract_sections(marked, doc_type)
            where: dict[int, str] = {}
            for name, body in sections.items():
                for m in re.finditer(r"\[\[TABLE (\d+)\]\]", body):
                    where.setdefault(int(m.group(1)), name)
            return [(where.get(t.index, "front_matter"), t) for t in tables]
        except Exception as e:
            logger.error(f"Table extraction failed for {filing_path}: {e}")
            return []

    # Section headings per form. MD&A is also recognised by the sentence some
    # filers (JPMorganChase) open it with instead of an "Item" heading.
    _SECTION_PATTERNS = {
        "10-K": {
            "item_1": r"item\s+1[\.\s:]+(?:business|description)",
            "item_1a": r"item\s+1a[\.\s:]+risk\s+factors",
            "item_7": r"item\s+7[\.\s:]+management"
            r"|the\s+following\s+is\s+management.s\s+discussion\s+and\s+analysis",
            "item_7a": r"item\s+7a[\.\s:]+quantitative",
            "item_8": r"item\s+8[\.\s:]+financial\s+statements",
        },
        "10-Q": {
            "item_1": r"item\s+1[\.\s:]+financial\s+statements",
            "item_2": r"item\s+2[\.\s:]+management"
            r"|the\s+following\s+is\s+management.s\s+discussion\s+and\s+analysis",
            "item_3": r"item\s+3[\.\s:]+quantitative",
            "item_4": r"item\s+4[\.\s:]+controls",
        },
    }

    def extract_sections(self, text: str, doc_type: str) -> dict[str, str]:
        """Split a 10-K/10-Q into its items without losing text.

        Parsed filings have no line breaks, so a heading cannot be told from
        a table-of-contents line or a cross-reference by position alone. The
        rules (bug S8: JPMorganChase 10-Qs kept 1-3% of their text and the
        10-K's MD&A was stored as item_8):

        - A match preceded by a comma or an opening quote is a cross-reference
          ("Refer to Part I, Item 1A: Risk Factors"), not a heading.
        - Consecutive matches of the same item collapse into one run (running
          page headers); each item keeps the run with the most text before the
          next run of another item, so table-of-contents lines and
          one-paragraph cross-reference stubs lose to the real section.
        - Text before the first section is kept as "front_matter" instead of
          being dropped.

        Returns {"full_text": text} when fewer than two items are found or the
        form type is not 10-K/10-Q.
        """
        patterns = self._SECTION_PATTERNS.get(doc_type)
        if patterns is None:
            return {"full_text": text}
        try:
            text_lower = text.lower()
            cands: list[tuple[int, str]] = []
            for name, pattern in patterns.items():
                for m in re.finditer(pattern, text_lower):
                    before = text_lower[max(0, m.start() - 3) : m.start()]
                    if "," in before or "\u201c" in before or '"' in before:
                        continue  # cross-reference, not a heading
                    cands.append((m.start(), name))
            cands.sort()

            runs: list[tuple[int, str]] = []
            for pos, name in cands:
                if not runs or runs[-1][1] != name:
                    runs.append((pos, name))

            best: dict[str, tuple[int, int]] = {}  # name -> (length, start)
            for k, (pos, name) in enumerate(runs):
                end = runs[k + 1][0] if k + 1 < len(runs) else len(text)
                if name not in best or end - pos > best[name][0]:
                    best[name] = (end - pos, pos)

            if len(best) < 2:
                logger.info(
                    f"Could not extract standard sections from {doc_type}, using full text"
                )
                return {"full_text": text}

            starts = sorted((pos, name) for name, (_, pos) in best.items())
            sections: dict[str, str] = {}
            front = text[: starts[0][0]].strip()
            if front:
                sections["front_matter"] = front
            for k, (pos, name) in enumerate(starts):
                end = starts[k + 1][0] if k + 1 < len(starts) else len(text)
                sections[name] = text[pos:end].strip()
            return sections
        except Exception as e:
            logger.error(f"Error extracting sections: {e}")
            return {"full_text": text}
