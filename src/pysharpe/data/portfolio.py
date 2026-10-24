"""Portfolio definition helpers.

Two related concerns live here:

* :class:`PortfolioRepository` discovers the lightweight ticker-list CSVs that
  the optimisation pipeline consumes.
* :class:`PortfolioStore` persists the richer, self-contained portfolio
  record documents (holdings + instrument metadata) that the
  portfolio-analytics engine reads.  The two stores are deliberately separate:
  the CSV repository is the optimiser's input contract and must not change.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from pysharpe.config import PySharpeSettings, get_settings
from pysharpe.exceptions import DataIngestionError, DataValidationError

logger = logging.getLogger(__name__)

PORTFOLIO_SCHEMA_VERSION = 1

#: Maximum legitimate annual fee as a decimal fraction.  PySharpe stores MERs
#: as fractions (``0.0009``), never percentage points (``0.09``); see
#: ``docs/GOTCHAS.md`` ("MER double-division").
MAX_DECIMAL_FEE = 0.10

#: Fraction tolerance used when comparing classification / cost aggregates.
_UNIT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PortfolioDefinition:
    """Representation of a portfolio definition loaded from disk.

    Attributes:
        name: Portfolio identifier (usually the CSV stem).
        tickers: Ordered tickers included in the portfolio.
        path: Filesystem path to the source CSV file.

    Example:
        >>> from pathlib import Path
        >>> from pysharpe.data.portfolio import PortfolioDefinition
        >>> definition = PortfolioDefinition("cad_growth", ("VFV.TO", "VCN.TO"), Path("cad_growth.csv"))
        >>> definition.ticker_set
        {'VFV.TO', 'VCN.TO'}
    """

    name: str
    tickers: Sequence[str]
    path: Path

    def __post_init__(self) -> None:
        if not self.tickers:
            raise ValueError(f"Portfolio {self.name} has no tickers")

    @property
    def ticker_set(self) -> set[str]:
        """Return the unique tickers in the portfolio.

        Example:
            >>> from pathlib import Path
            >>> from pysharpe.data.portfolio import PortfolioDefinition
            >>> PortfolioDefinition("cad_portfolio", ("VFV.TO", "VFV.TO", "VCN.TO"), Path("cad_portfolio.csv")).ticker_set
            {'VFV.TO', 'VCN.TO'}
        """

        return set(self.tickers)


def read_tickers(path: Path) -> list[str]:
    """Read tickers from a newline-delimited file or a structured CSV.

    If the file is a structured CSV, it attempts to extract the 'ticker' or
    'symbol' column. Otherwise, it treats every non-comment line as a ticker.

    Args:
        path: File containing tickers.

    Returns:
        A list preserving the order of appearance while removing duplicates.

    Example:
        >>> from pathlib import Path
        >>> path = Path('example.csv')
        >>> _ = path.write_text('ticker,value\\nVFV.TO,100\\nVCN.TO,200', encoding='utf-8')
        >>> read_tickers(path)
        ['VFV.TO', 'VCN.TO']
        >>> path.unlink()
    """

    tickers: list[str] = []
    seen: set[str] = set()

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        return []

    # If the file contains commas, attempt to parse it as a CSV.
    if "," in lines[0]:
        reader = csv.reader(lines)
        header = next(reader)

        # Look for a known ticker column header
        ticker_idx = -1
        for i, col in enumerate(header):
            cleaned_col = col.strip().lower()
            if cleaned_col in ("ticker", "symbol", "name"):
                ticker_idx = i
                break

        # If no explicit header is found, assume the first column is the ticker
        # and treat the first row as data.
        if ticker_idx == -1:
            ticker_idx = 0
            first_val = header[0].strip()
            if first_val and first_val not in seen:
                tickers.append(first_val)
                seen.add(first_val)

        for row in reader:
            if not row or len(row) <= ticker_idx:
                continue
            cleaned = row[ticker_idx].strip()
            if cleaned and cleaned not in seen:
                tickers.append(cleaned)
                seen.add(cleaned)
    else:
        # Simple newline-delimited file
        for line in lines:
            if line not in seen:
                tickers.append(line)
                seen.add(line)

    return tickers


def _resolve_store_directory(
    settings: PySharpeSettings | None,
    directory: Path | None,
    default: Callable[[PySharpeSettings], Path],
) -> tuple[PySharpeSettings, Path]:
    """Resolve the settings and directory used by a portfolio store.

    Parameters
    ----------
    settings :
        Settings to use, or ``None`` to use the process-wide settings.
    directory :
        Explicit directory override, or ``None`` to use the settings default.
    default :
        Selector for the default directory on the resolved settings.

    Returns
    -------
    tuple
        The resolved settings and the resolved directory.
    """

    resolved_settings = settings or get_settings()
    return resolved_settings, Path(directory or default(resolved_settings))


class PortfolioRepository:
    """Load portfolio CSV files from a directory.

    Example:
        >>> from pysharpe.data.portfolio import PortfolioRepository
        >>> repo = PortfolioRepository()
        >>> isinstance(repo.list_portfolios(), list)
        True
    """

    def __init__(
        self,
        settings: PySharpeSettings | None = None,
        *,
        directory: Path | None = None,
    ) -> None:
        self.settings, self._directory = _resolve_store_directory(
            settings,
            directory,
            lambda resolved: resolved.portfolio_dir,
        )
        self._portfolios: dict[str, PortfolioDefinition] = {}
        self.refresh()

    @property
    def directory(self) -> Path:
        """Directory currently scanned for portfolio CSV files."""

        return self._directory

    def refresh(self) -> None:
        """Reload portfolio definitions from disk.

        Example:
            >>> from pysharpe.data.portfolio import PortfolioRepository
            >>> repo = PortfolioRepository()
            >>> repo.refresh()
        """

        self._portfolios.clear()
        directory = self.directory
        if not directory.exists():
            logger.warning("Portfolio directory not found: %s", directory)
            return

        for csv_path in sorted(directory.glob("*.csv")):
            try:
                tickers = read_tickers(csv_path)
            except FileNotFoundError:
                logger.error("Portfolio file missing: %s", csv_path)
                continue

            if not tickers:
                logger.warning("Skipping empty portfolio file: %s", csv_path.name)
                continue

            definition = PortfolioDefinition(
                name=csv_path.stem,
                tickers=tuple(tickers),
                path=csv_path,
            )
            self._portfolios[definition.name] = definition

    def list_portfolios(self) -> list[PortfolioDefinition]:
        """Return all discovered portfolio definitions sorted by name.

        Example:
            >>> from pysharpe.data.portfolio import PortfolioRepository
            >>> repo = PortfolioRepository()
            >>> isinstance(repo.list_portfolios(), list)
            True
        """

        return sorted(self._portfolios.values(), key=lambda item: item.name)

    def get_portfolio(self, name: str) -> PortfolioDefinition:
        """Retrieve a portfolio definition by name or direct path.

        Args:
            name: Portfolio identifier or filesystem path to a CSV.

        Returns:
            Matching :class:`PortfolioDefinition` instance.

        Raises:
            FileNotFoundError: If no matching CSV could be located.
            ValueError: If the resolved CSV is empty.

        Example:
            >>> from pathlib import Path
            >>> from pysharpe.data.portfolio import PortfolioRepository
            >>> repo = PortfolioRepository()
            >>> portfolio_dir = repo.directory
            >>> (portfolio_dir / 'cad_portfolio.csv').write_text('VFV.TO', encoding='utf-8')
            >>> repo.refresh()
            >>> repo.get_portfolio('cad_portfolio').name
            'cad_portfolio'
        """

        if name in self._portfolios:
            return self._portfolios[name]

        # allow direct path lookups
        candidate = Path(name)
        if candidate.exists() and candidate.is_file():
            tickers = read_tickers(candidate)
            if not tickers:
                raise ValueError(f"Portfolio file {candidate} contains no tickers")
            return PortfolioDefinition(candidate.stem, tuple(tickers), candidate)

        raise FileNotFoundError(f"Portfolio file not found: {name}")

    def iter_definitions(
        self, names: Iterable[str] | None = None
    ) -> Iterable[PortfolioDefinition]:
        """Yield portfolio definitions for the requested names.

        Args:
            names: Optional iterable of portfolio names. When omitted every
                definition discovered on disk is yielded.

        Yields:
            :class:`PortfolioDefinition` objects.

        Example:
            >>> from pysharpe.data.portfolio import PortfolioRepository
            >>> repo = PortfolioRepository()
            >>> list(repo.iter_definitions([]))
            []
        """

        if names is None:
            yield from self.list_portfolios()
            return

        for name in names:
            yield self.get_portfolio(name)


# ---------------------------------------------------------------------------
# Portfolio analytics domain model
# ---------------------------------------------------------------------------

#: Top-level keys owned by :class:`PortfolioStore`; anything else is preserved.
_KNOWN_RECORD_KEYS = frozenset(
    {
        "schema_version",
        "artifact_version",
        "name",
        "base_currency",
        "account_type",
        "as_of",
        "holdings",
        "instruments",
        "constituents",
    }
)


def _coerce_date(value: object, *, field_name: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise DataValidationError(
            f"{field_name} must be an ISO-8601 date; got {value!r}"
        ) from exc


def _coerce_datetime(value: object, *, field_name: str) -> datetime:
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise DataValidationError(
            f"{field_name} must be an ISO-8601 timestamp; got {value!r}"
        ) from exc


def _validate_classification_weights(
    ticker: str,
    classifications: Sequence[ClassificationRecord],
) -> None:
    """Require every taxonomy present on an instrument to sum to 1.0.

    A *missing* taxonomy is permitted (it becomes ``UNKNOWN`` at analysis
    time); a taxonomy that is present but does not sum to 1.0 is a data error.
    """

    totals: dict[str, float] = {}
    for record in classifications:
        totals[record.taxonomy] = totals.get(record.taxonomy, 0.0) + record.weight
    for taxonomy, total in totals.items():
        if not math.isclose(total, 1.0, abs_tol=_UNIT_TOLERANCE):
            raise DataValidationError(
                f"Classifications for {ticker!r} in taxonomy {taxonomy!r} must "
                f"sum to 1.0; got {total}"
            )


@dataclass(frozen=True)
class Provenance:
    """Trace the origin and effective date of a single portfolio fact.

    Attributes:
        source: Where the fact came from, e.g. ``"user"``, ``"issuer"`` or
            ``"portfolio_config.json"``.
        as_of: The date the fact was true (its effective date).
        retrieved_at: UTC timestamp of when PySharpe obtained the fact.
        is_estimate: ``True`` when the fact is an assumption, not a published
            figure.
    """

    source: str
    as_of: date
    retrieved_at: datetime
    is_estimate: bool = True

    def __post_init__(self) -> None:
        if not self.source:
            raise DataValidationError("Provenance.source must be non-empty")
        if self.retrieved_at.tzinfo is None:
            object.__setattr__(
                self, "retrieved_at", self.retrieved_at.replace(tzinfo=timezone.utc)
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible mapping."""

        return {
            "source": self.source,
            "as_of": self.as_of.isoformat(),
            "retrieved_at": self.retrieved_at.astimezone(timezone.utc).isoformat(),
            "is_estimate": self.is_estimate,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Provenance:
        """Reconstruct a :class:`Provenance` from a JSON mapping."""

        try:
            return cls(
                source=str(payload["source"]),
                as_of=_coerce_date(payload["as_of"], field_name="provenance.as_of"),
                retrieved_at=_coerce_datetime(
                    payload["retrieved_at"], field_name="provenance.retrieved_at"
                ),
                is_estimate=bool(payload.get("is_estimate", True)),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"Provenance is missing required field {exc}"
            ) from exc


@dataclass(frozen=True)
class ClassificationRecord:
    """A single instrument-exposure classification row.

    Attributes:
        taxonomy: The exposure dimension, e.g. ``"region"`` or ``"asset_class"``.
        category: The category within the taxonomy, e.g. ``"US"`` or ``"equity"``.
        weight: Fraction of the instrument attributable to the category (0..1).
        provenance: Where the classification came from.
    """

    taxonomy: str
    category: str
    weight: float
    provenance: Provenance

    def __post_init__(self) -> None:
        if not self.taxonomy or not self.category:
            raise DataValidationError(
                "ClassificationRecord.taxonomy and .category must be non-empty"
            )
        if not math.isfinite(self.weight) or not 0.0 <= self.weight <= 1.0:
            raise DataValidationError(
                f"Classification weight for {self.taxonomy}/{self.category} must "
                f"be within [0, 1]; got {self.weight}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "taxonomy": self.taxonomy,
            "category": self.category,
            "weight": self.weight,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ClassificationRecord:
        try:
            provenance_payload = payload["provenance"]
            if not isinstance(provenance_payload, Mapping):
                raise DataValidationError("classification.provenance must be an object")
            return cls(
                taxonomy=str(payload["taxonomy"]),
                category=str(payload["category"]),
                weight=float(payload["weight"]),
                provenance=Provenance.from_dict(provenance_payload),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"ClassificationRecord is missing required field {exc}"
            ) from exc


def _validate_fee_components(
    *,
    mer: float | None,
    management_fee: float | None,
    mer_subject: str,
    management_fee_subject: str,
    suffix: str = "",
) -> None:
    """Validate MER and management-fee values as non-negative decimal fractions.

    MER and management fees must be expressed as decimal fractions (e.g.
    ``0.0025``), never as percentage points.  A management fee may not
    exceed the total MER.

    Parameters
    ----------
    mer :
        Total MER as a decimal fraction, or ``None`` when unknown.
    management_fee :
        Management-fee portion of the MER, or ``None`` when unpublished.
    mer_subject :
        Owner descriptor for the MER in the error messages, e.g.
        ``"ExpenseRate.mer"`` or ``"mer for 'VFV.TO'"``.
    management_fee_subject :
        Owner descriptor for the management fee in the error messages.
    suffix :
        Extra text appended to the "exceeds mer" message.
    """

    for subject, value in (
        (mer_subject, mer),
        (management_fee_subject, management_fee),
    ):
        if value is None:
            continue
        if not math.isfinite(value) or value < 0.0:
            raise DataValidationError(
                f"{subject} must be a non-negative finite decimal fraction; got {value}"
            )
        if value >= MAX_DECIMAL_FEE:
            raise DataValidationError(
                f"{subject} must be a decimal fraction (< {MAX_DECIMAL_FEE}), "
                f"never percentage points; got {value}"
            )
    if (
        mer is not None
        and management_fee is not None
        and management_fee > mer + _UNIT_TOLERANCE
    ):
        raise DataValidationError(
            f"management_fee ({management_fee}) exceeds mer ({mer}){suffix}"
        )


@dataclass(frozen=True)
class ExpenseRate:
    """One dated recurring-expense row for an instrument.

    Attributes:
        mer: Total MER as a decimal fraction.
        management_fee: Declared management-fee portion, if published.
        provenance: Where the row came from; ``provenance.as_of`` is the rate's
            effective date.
    """

    mer: float
    management_fee: float | None = None
    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        _validate_fee_components(
            mer=self.mer,
            management_fee=self.management_fee,
            mer_subject="ExpenseRate.mer",
            management_fee_subject="ExpenseRate.management_fee",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mer": self.mer,
            "management_fee": self.management_fee,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExpenseRate:
        provenance_raw = payload.get("provenance")
        return cls(
            mer=float(payload["mer"]),
            management_fee=_optional_float(payload.get("management_fee")),
            provenance=(
                Provenance.from_dict(provenance_raw)
                if isinstance(provenance_raw, Mapping)
                else None
            ),
        )


@dataclass(frozen=True)
class InstrumentRecord:
    """Metadata for one instrument held in a portfolio.

    Attributes:
        ticker: Canonical ticker, e.g. ``"VFV.TO"``.
        name: Human-readable name (optional).
        currency: Denomination currency of the instrument.
        domicile: Fund/security domicile (tax-relevant, distinct from exposure).
        mer: Total management expense ratio as a decimal fraction, or ``None``
            when unknown.  Never fabricated as ``0.0``.
        management_fee: The management-fee portion of the MER, if published.
        expense: Provenance of the expense figures (effective date).
        classifications: Direct exposure classifications for this instrument.
        fee_history: Dated expense rows used to pick the rate effective at a
            snapshot's date.  When empty, ``mer`` / ``management_fee`` are used
            directly.
    """

    ticker: str
    name: str = ""
    currency: str = "CAD"
    domicile: str = "CA"
    mer: float | None = None
    management_fee: float | None = None
    expense: Provenance | None = None
    classifications: tuple[ClassificationRecord, ...] = ()
    fee_history: tuple[ExpenseRate, ...] = ()

    def __post_init__(self) -> None:
        if not self.ticker:
            raise DataValidationError("InstrumentRecord.ticker must be non-empty")
        _validate_fee_components(
            mer=self.mer,
            management_fee=self.management_fee,
            mer_subject=f"mer for {self.ticker!r}",
            management_fee_subject=f"management_fee for {self.ticker!r}",
            suffix=f" for {self.ticker!r}",
        )
        _validate_classification_weights(self.ticker, self.classifications)

    def effective_expense(
        self, as_of: date | None
    ) -> tuple[float | None, float | None, Provenance | None]:
        """Return ``(mer, management_fee, provenance)`` effective at *as_of*.

        With no ``fee_history`` the live values are returned unchanged.  With a
        history, the row with the greatest ``provenance.as_of <= as_of`` is
        selected; if ``as_of`` precedes every row the expense is ``UNKNOWN``
        (``None``) and is never extrapolated backwards.
        """

        if not self.fee_history:
            return self.mer, self.management_fee, self.expense
        candidates = [
            row
            for row in self.fee_history
            if as_of is None or row.provenance is None or row.provenance.as_of <= as_of
        ]
        if not candidates:
            return None, None, None
        chosen = max(
            candidates,
            key=lambda row: (
                row.provenance.as_of if row.provenance is not None else date.min
            ),
        )
        return chosen.mer, chosen.management_fee, chosen.provenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "name": self.name,
            "currency": self.currency,
            "domicile": self.domicile,
            "mer": self.mer,
            "management_fee": self.management_fee,
            "expense": self.expense.to_dict() if self.expense else None,
            "classifications": [c.to_dict() for c in self.classifications],
            "fee_history": [row.to_dict() for row in self.fee_history],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> InstrumentRecord:
        try:
            expense_raw = payload.get("expense")
            classifications_raw = payload.get("classifications", [])
            fee_history_raw = payload.get("fee_history", [])
            return cls(
                ticker=str(payload["ticker"]),
                name=str(payload.get("name", "")),
                currency=str(payload.get("currency", "CAD")),
                domicile=str(payload.get("domicile", "CA")),
                mer=_optional_float(payload.get("mer")),
                management_fee=_optional_float(payload.get("management_fee")),
                expense=(
                    Provenance.from_dict(expense_raw)
                    if isinstance(expense_raw, Mapping)
                    else None
                ),
                classifications=tuple(
                    ClassificationRecord.from_dict(row) for row in classifications_raw
                ),
                fee_history=tuple(
                    ExpenseRate.from_dict(row) for row in fee_history_raw
                ),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"InstrumentRecord is missing required field {exc}"
            ) from exc


@dataclass(frozen=True)
class ConstituentHolding:
    """One look-through row: a slice of a fund attributable to a constituent.

    Attributes:
        fund_ticker: The fund this row belongs to.
        constituent_key: A ticker, or an ISO country code for a country sleeve.
        weight: Fund value attributable to the constituent (``sum <= 1.0``);
            the residual is reported as ``UNCLASSIFIED``.
        provenance: Where the look-through row came from.
    """

    fund_ticker: str
    constituent_key: str
    weight: float
    provenance: Provenance

    def __post_init__(self) -> None:
        if not self.fund_ticker or not self.constituent_key:
            raise DataValidationError(
                "ConstituentHolding.fund_ticker and .constituent_key must be non-empty"
            )
        if self.fund_ticker == self.constituent_key:
            raise DataValidationError(
                f"Constituent {self.constituent_key!r} cannot reference its own fund"
            )
        if not math.isfinite(self.weight) or not 0.0 <= self.weight <= 1.0:
            raise DataValidationError(
                f"Constituent weight for {self.fund_ticker!r}/{self.constituent_key!r} "
                f"must be within [0, 1]; got {self.weight}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fund_ticker": self.fund_ticker,
            "constituent_key": self.constituent_key,
            "weight": self.weight,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConstituentHolding:
        try:
            provenance_payload = payload["provenance"]
            if not isinstance(provenance_payload, Mapping):
                raise DataValidationError("constituent.provenance must be an object")
            return cls(
                fund_ticker=str(payload["fund_ticker"]),
                constituent_key=str(payload["constituent_key"]),
                weight=float(payload["weight"]),
                provenance=Provenance.from_dict(provenance_payload),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"ConstituentHolding is missing required field {exc}"
            ) from exc


@dataclass(frozen=True)
class Holding:
    """A single position in a portfolio.

    ``market_value`` (the position's worth in the portfolio's base currency) is
    the authoritative input for valuation; ``shares`` is optional display
    metadata.  Negative market values are permitted at construction so the
    analysis layer can surface them explicitly rather than silently dropping
    them.

    Attributes:
        ticker: The instrument ticker, or ``"CASH"`` for a cash balance.
        market_value: Position value in base-currency dollars.
        shares: Optional share count.
        account: Optional account label (``"TFSA"`` / ``"RRSP"`` / ``"NON_REG"``).
        is_cash: ``True`` when the position is a cash balance.
    """

    ticker: str
    market_value: float
    shares: float | None = None
    account: str | None = None
    is_cash: bool = False

    def __post_init__(self) -> None:
        if not self.ticker:
            raise DataValidationError("Holding.ticker must be non-empty")
        if not math.isfinite(self.market_value):
            raise DataValidationError(
                f"Market value for {self.ticker!r} must be finite; got "
                f"{self.market_value}"
            )
        if self.shares is not None and not math.isfinite(self.shares):
            raise DataValidationError(
                f"Share count for {self.ticker!r} must be finite; got {self.shares}"
            )

    @property
    def is_cash_position(self) -> bool:
        """Return ``True`` when the holding is a cash balance."""

        return self.is_cash or self.ticker.strip().upper() == "CASH"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "market_value": self.market_value,
            "shares": self.shares,
            "account": self.account,
            "is_cash": self.is_cash,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Holding:
        try:
            return cls(
                ticker=str(payload["ticker"]),
                market_value=float(payload["market_value"]),
                shares=_optional_float(payload.get("shares")),
                account=(str(payload["account"]) if payload.get("account") else None),
                is_cash=bool(payload.get("is_cash", False)),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"Holding is missing required field {exc}"
            ) from exc


@dataclass(frozen=True)
class PortfolioRecord:
    """A self-contained, reproducible portfolio snapshot.

    The record stores the inputs needed to reproduce an analysis: holdings,
    the full instrument metadata referenced by those holdings, and any
    ETF look-through constituent rows.  It deliberately stores *inputs*, not
    computed outputs.

    Attributes:
        name: Portfolio identifier.
        base_currency: Currency all values are expressed in (CAD by default).
        account_type: Account wrapper (TFSA by default).
        as_of: Optional snapshot date used for expense effective-date selection
            and staleness reporting.
        holdings: The positions.
        instruments: Metadata for every referenced instrument.
        constituents: ETF look-through rows (user-supplied; never invented).
    """

    name: str
    base_currency: str = "CAD"
    account_type: str = "TFSA"
    as_of: date | None = None
    holdings: tuple[Holding, ...] = ()
    instruments: tuple[InstrumentRecord, ...] = ()
    constituents: tuple[ConstituentHolding, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise DataValidationError("PortfolioRecord.name must be non-empty")
        seen_instruments: set[str] = set()
        for instrument in self.instruments:
            if instrument.ticker in seen_instruments:
                raise DataValidationError(
                    f"Duplicate instrument {instrument.ticker!r} in portfolio"
                )
            seen_instruments.add(instrument.ticker)
        seen_holdings: set[tuple[str, str | None]] = set()
        for holding in self.holdings:
            key = (holding.ticker, holding.account)
            if key in seen_holdings:
                raise DataValidationError(
                    f"Duplicate holding {holding.ticker!r} ({holding.account!r})"
                )
            seen_holdings.add(key)
        seen_constituents: set[tuple[str, str]] = set()
        for constituent in self.constituents:
            key = (constituent.fund_ticker, constituent.constituent_key)
            if key in seen_constituents:
                raise DataValidationError(f"Duplicate constituent row {key}")
            seen_constituents.add(key)

    def instrument(self, ticker: str) -> InstrumentRecord | None:
        """Return the metadata for *ticker*, or ``None`` when absent."""

        for instrument in self.instruments:
            if instrument.ticker == ticker:
                return instrument
        return None

    def constituents_for(self, fund_ticker: str) -> tuple[ConstituentHolding, ...]:
        """Return the look-through rows belonging to *fund_ticker*."""

        return tuple(row for row in self.constituents if row.fund_ticker == fund_ticker)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the record to a JSON-compatible mapping."""

        return {
            "name": self.name,
            "base_currency": self.base_currency,
            "account_type": self.account_type,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "holdings": [holding.to_dict() for holding in self.holdings],
            "instruments": [item.to_dict() for item in self.instruments],
            "constituents": [row.to_dict() for row in self.constituents],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PortfolioRecord:
        """Reconstruct a :class:`PortfolioRecord` from a JSON mapping."""

        try:
            as_of_raw = payload.get("as_of")
            holdings_raw = payload.get("holdings", [])
            instruments_raw = payload.get("instruments", [])
            constituents_raw = payload.get("constituents", [])
            return cls(
                name=str(payload["name"]),
                base_currency=str(payload.get("base_currency", "CAD")),
                account_type=str(payload.get("account_type", "TFSA")),
                as_of=(
                    _coerce_date(as_of_raw, field_name="as_of")
                    if as_of_raw is not None
                    else None
                ),
                holdings=tuple(Holding.from_dict(row) for row in holdings_raw),
                instruments=tuple(
                    InstrumentRecord.from_dict(row) for row in instruments_raw
                ),
                constituents=tuple(
                    ConstituentHolding.from_dict(row) for row in constituents_raw
                ),
            )
        except KeyError as exc:
            raise DataValidationError(
                f"Portfolio record is missing required field {exc}"
            ) from exc


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)  # type: ignore[arg-type]


class PortfolioStore:
    """Persist :class:`PortfolioRecord` snapshots as one JSON document each.

    Documents live at ``<portfolio_store_dir>/<name>.json``.  The format is
    text and diffable, mirroring the existing collation metadata convention
    (``<name>_metadata.json``).  ``schema_version`` and ``artifact_version``
    are written for forward compatibility, and unknown top-level keys are
    preserved when a document is rewritten.

    Example:
        >>> from pathlib import Path
        >>> from pysharpe.data.portfolio import PortfolioStore
        >>> store = PortfolioStore(directory=Path('tmp-portfolios'))
        >>> isinstance(store.list_portfolios(), list)
        True
    """

    def __init__(
        self,
        settings: PySharpeSettings | None = None,
        *,
        directory: Path | None = None,
    ) -> None:
        self.settings, self._directory = _resolve_store_directory(
            settings,
            directory,
            lambda resolved: resolved.portfolio_store_dir,
        )

    @property
    def directory(self) -> Path:
        """Directory currently holding the JSON portfolio records."""

        return self._directory

    def path_for(self, name: str) -> Path:
        """Return the on-disk path for *name*, validating the identifier."""

        if not name or name in {".", ".."} or Path(name).name != name:
            raise DataValidationError(f"Invalid portfolio store name: {name!r}")
        return self._directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        """Return ``True`` when a record named *name* is stored."""

        return self.path_for(name).is_file()

    def list_portfolios(self) -> list[str]:
        """Return the names of all stored portfolio records, sorted."""

        if not self._directory.exists():
            return []
        return sorted(path.stem for path in self._directory.glob("*.json"))

    def save(self, record: PortfolioRecord) -> Path:
        """Create or overwrite the record, returning the written path."""

        self._directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(record.name)
        payload: dict[str, Any] = {
            "schema_version": PORTFOLIO_SCHEMA_VERSION,
            "artifact_version": self.settings.artifact_version,
        }
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read existing portfolio record at %s", path)
            else:
                if isinstance(existing, Mapping):
                    for key, value in existing.items():
                        if key not in _KNOWN_RECORD_KEYS:
                            payload.setdefault(str(key), value)
        payload.update(record.to_dict())
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path

    def load(self, name: str) -> PortfolioRecord:
        """Load the record named *name* (or a direct ``*.json`` path).

        Raises:
            FileNotFoundError: If no record exists for *name*.
            DataIngestionError: If the document cannot be read, parsed, or uses
                a newer schema version than this build supports.
        """

        candidate = Path(name).expanduser()
        path = candidate if candidate.is_file() else self.path_for(name)
        if not path.is_file():
            raise FileNotFoundError(f"Portfolio record not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataIngestionError(
                f"Cannot read portfolio record: {path}\nDetails: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise DataIngestionError(f"Portfolio record must be a JSON object: {path}")
        version = payload.get("schema_version", PORTFOLIO_SCHEMA_VERSION)
        if isinstance(version, int) and version > PORTFOLIO_SCHEMA_VERSION:
            raise DataIngestionError(
                f"Portfolio record {path} uses schema_version {version}, but this "
                f"build supports up to {PORTFOLIO_SCHEMA_VERSION}."
            )
        return PortfolioRecord.from_dict(payload)

    def delete(self, name: str) -> None:
        """Delete the record named *name* if it exists."""

        path = self.path_for(name)
        if path.exists():
            path.unlink()


# ---------------------------------------------------------------------------
# Metadata loaders (declared classifications + MERs + look-through rows)
# ---------------------------------------------------------------------------


def instruments_from_mappings(
    *,
    mer_mapping: Mapping[str, float] | None = None,
    region_mapping: Mapping[str, str] | None = None,
    management_fees: Mapping[str, float] | None = None,
    classifications: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    fee_history: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    as_of: date | None = None,
    retrieved_at: datetime | None = None,
    source: str = "portfolio_config.json",
    is_estimate: bool = True,
    base_currency: str = "CAD",
) -> tuple[InstrumentRecord, ...]:
    """Build instrument records from declared MER / region mappings.

    This mirrors the existing ``portfolio_config.json`` convention
    (``mer_mapping`` / ``geo_mapping``) without changing its meaning for the
    optimiser.  Every derived field is tagged with an explicit
    :class:`Provenance` so it is visible in the analysis output as a declared
    (estimated) fact rather than a looked-through one.
    """

    effective_as_of = as_of or date.today()
    stamp = retrieved_at or datetime.now(timezone.utc)
    provenance = Provenance(
        source=source,
        as_of=effective_as_of,
        retrieved_at=stamp,
        is_estimate=is_estimate,
    )
    mer_mapping = mer_mapping or {}
    region_mapping = region_mapping or {}
    management_fees = management_fees or {}
    explicit = classifications or {}
    history = fee_history or {}

    tickers: list[str] = []
    for mapping in (mer_mapping, region_mapping, management_fees, explicit, history):
        for ticker in mapping:
            if ticker not in tickers:
                tickers.append(ticker)

    records: list[InstrumentRecord] = []
    for ticker in tickers:
        resolved: list[ClassificationRecord] = []
        for row in explicit.get(ticker, ()):
            resolved.append(
                ClassificationRecord(
                    taxonomy=str(row["taxonomy"]),
                    category=str(row["category"]),
                    weight=float(row["weight"]),
                    provenance=provenance,
                )
            )
        region = region_mapping.get(ticker)
        if region and not any(r.taxonomy == "region" for r in resolved):
            resolved.append(
                ClassificationRecord(
                    taxonomy="region",
                    category=str(region),
                    weight=1.0,
                    provenance=provenance,
                )
            )
        mer = mer_mapping.get(ticker)
        history_rows = tuple(
            ExpenseRate(
                mer=float(row["mer"]),
                management_fee=_optional_float(row.get("management_fee")),
                provenance=Provenance(
                    source=source,
                    as_of=_coerce_date(
                        row.get("as_of", effective_as_of),
                        field_name="fee_history.as_of",
                    ),
                    retrieved_at=stamp,
                    is_estimate=is_estimate,
                ),
            )
            for row in history.get(ticker, ())
        )
        records.append(
            InstrumentRecord(
                ticker=ticker,
                currency=base_currency,
                mer=float(mer) if mer is not None else None,
                management_fee=(
                    float(management_fees[ticker])
                    if ticker in management_fees
                    else None
                ),
                expense=provenance if mer is not None else None,
                classifications=tuple(resolved),
                fee_history=history_rows,
            )
        )
    return tuple(records)


def load_portfolio_metadata(
    path: Path | str,
    *,
    as_of: date | None = None,
    retrieved_at: datetime | None = None,
) -> tuple[tuple[InstrumentRecord, ...], tuple[ConstituentHolding, ...]]:
    """Load instrument metadata and look-through rows from a JSON file.

    Two shapes are accepted:

    * A full record-style document with ``"instruments"`` / ``"constituents"``
      lists (each parsed by the corresponding ``from_dict``).
    * A mapping-style document with ``"mer_mapping"`` / ``"geo_mapping"`` /
      ``"management_fees"`` / ``"classifications"`` / ``"constituents"`` keys
      (the ``portfolio_config.json`` convention, extended with explicit
      classifications and ``constituents`` as ``{fund: {key: weight}}``).

    Raises:
        DataIngestionError: If the file is missing or unparseable.
        DataValidationError: If the payload shape is not recognised.
    """

    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise DataIngestionError(f"Portfolio metadata file not found: {candidate}")
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataIngestionError(
            f"Cannot read portfolio metadata: {candidate}\nDetails: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise DataValidationError("Portfolio metadata must be a JSON object")

    stamp = retrieved_at or datetime.now(timezone.utc)

    if "instruments" in payload:
        instruments_raw = payload.get("instruments", [])
        constituents_raw = payload.get("constituents", [])
        instruments = tuple(InstrumentRecord.from_dict(row) for row in instruments_raw)
        full_constituents = tuple(
            ConstituentHolding.from_dict(row) for row in constituents_raw
        )
        return instruments, full_constituents

    provenance = Provenance(
        source=str(candidate),
        as_of=as_of or date.today(),
        retrieved_at=stamp,
        is_estimate=True,
    )
    instruments = instruments_from_mappings(
        mer_mapping=payload.get("mer_mapping") or {},
        region_mapping=payload.get("geo_mapping") or {},
        management_fees=payload.get("management_fees") or {},
        classifications=payload.get("classifications") or {},
        fee_history=payload.get("fee_history") or {},
        as_of=as_of,
        retrieved_at=stamp,
        source=str(candidate),
    )
    constituents: list[ConstituentHolding] = []
    raw_constituents = payload.get("constituents") or {}
    if isinstance(raw_constituents, Mapping):
        for fund_ticker, rows in raw_constituents.items():
            if not isinstance(rows, Mapping):
                raise DataValidationError(
                    f"Constituents for {fund_ticker!r} must be an object mapping "
                    f"constituent key to weight"
                )
            for key, weight in rows.items():
                constituents.append(
                    ConstituentHolding(
                        fund_ticker=str(fund_ticker),
                        constituent_key=str(key),
                        weight=float(weight),
                        provenance=provenance,
                    )
                )
    return instruments, tuple(constituents)
