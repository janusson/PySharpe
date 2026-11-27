"""Price history fetching abstractions."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _default_duckdb_cache_path() -> str:
    from pysharpe.config import get_settings

    settings = get_settings()
    settings.ensure_directories()
    return str(settings.cache_dir / "pysharpe_cache.db")


def align_fx_rates(
    fx_series: pd.Series,
    target_index: pd.Index,
    *,
    max_staleness_days: int | None = 7,
) -> pd.Series:
    """Causally align FX observations to ``target_index`` without lookahead or stale carry.

    Missing FX dates are forward-filled strictly in chronological order (never
    backfilled). When ``max_staleness_days`` is provided, carried observations
    whose age exceeds ``max_staleness_days`` calendar days from the latest
    observed non-NaN FX quote are cleared to ``NaN``.
    """

    if max_staleness_days is not None and max_staleness_days < 0:
        raise ValueError("max_staleness_days must be non-negative or None.")

    aligned = fx_series.reindex(target_index)
    order = target_index.argsort(kind="stable")
    ordered_fx = aligned.iloc[order]
    filled_fx = ordered_fx.ffill()

    if max_staleness_days is not None and len(ordered_fx) > 0:
        ordered_dates = pd.Series(
            pd.to_datetime(target_index[order]),
            index=ordered_fx.index,
        )
        last_obs_dates = ordered_dates.where(ordered_fx.notna()).ffill()
        stale_mask = (ordered_dates - last_obs_dates) > pd.Timedelta(
            days=max_staleness_days
        )
        filled_fx = filled_fx.where(~stale_mask)

    return filled_fx.iloc[order.argsort()]


def apply_fx_conversion(
    prices: pd.DataFrame,
    base_currency: str = "CAD",
    fetcher: PriceFetcher | None = None,
    *,
    max_fx_staleness_days: int | None = 7,
) -> pd.DataFrame:
    """Adjust price data for foreign exchange rates.

    Args:
        prices: Historical price data with tickers as columns.
        base_currency: The target currency for all assets (default "CAD").
        fetcher: Optional PriceFetcher to use for downloading FX data.
        max_fx_staleness_days: Maximum calendar age allowed when carrying
            forward the most recent observed FX quote (default ``7`` days,
            bridging weekends and extended exchange holidays). Rows whose most
            recent FX quote is older than this limit are excluded alongside
            uncovered leading rows. Pass ``None`` to allow unbounded causal
            forward-fill.

    Returns:
        DataFrame with all prices converted to the base currency.

    Raises:
        ValueError: If ``max_fx_staleness_days`` is negative, FX data cannot
            be downloaded or is empty, or all rows are excluded.
    """

    if max_fx_staleness_days is not None and max_fx_staleness_days < 0:
        raise ValueError("max_fx_staleness_days must be non-negative or None.")

    if fetcher is None:
        fetcher = YFinancePriceFetcher()

    # Normalize to tz-naive so multiplication against tz-naive FX rates never raises TypeError.
    if isinstance(prices.index, pd.DatetimeIndex) and prices.index.tz is not None:
        idx = prices.index
        prices = prices.copy()
        prices.index = idx.tz_localize(None)

    adjusted_prices = prices.copy()
    rows_to_exclude = pd.Series(False, index=prices.index)

    start_date = pd.Timestamp(prices.index.min()).strftime("%Y-%m-%d")
    # yfinance `end` is exclusive; advance by 1 day so the final price date is included.
    end_date = (pd.Timestamp(prices.index.max()) + pd.Timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )

    for ticker in prices.columns:
        currency = None
        # Check metadata and proxy map first (offline resolution)
        try:
            from pysharpe.config import get_settings, get_ticker_metadata

            settings = get_settings()
            proxy_map = getattr(settings, "proxy_map", None)
            meta = get_ticker_metadata(ticker, proxy_map=proxy_map)
            if meta.get("is_cad_denominated") and base_currency.upper() == "CAD":
                currency = "CAD"
            elif meta.get("is_us_domiciled") and not meta.get("is_cad_denominated"):
                currency = "USD"
            elif proxy_map:
                for p_cfg in proxy_map.values():
                    if isinstance(p_cfg, dict) and p_cfg.get("proxy") == ticker:
                        if p_cfg.get("fx_adjust"):
                            currency = "USD"
                        break
        except Exception:
            pass

        # Suffix-based conventions
        if currency is None:
            ticker_upper = ticker.upper()
            if any(
                ticker_upper.endswith(s)
                for s in (".TO", ".V", ".VN", ".NE", ".NEO", ".CN", ".CSE")
            ):
                currency = "CAD"
            elif "-USD" in ticker_upper:
                currency = "USD"

        # Attempt remote currency resolution via yfinance if not determined offline
        if currency is None:
            try:
                ticker_info = yf.Ticker(ticker).info
                currency = ticker_info.get("currency")
            except Exception as exc:
                logger.warning(
                    "Could not determine currency for %s remotely: %s.",
                    ticker,
                    exc,
                )

        # Fallback for standard US tickers when offline
        if currency is None:
            ticker_upper = ticker.upper()
            if "." not in ticker_upper and ticker_upper.isalpha():
                currency = "USD"
            else:
                raise ValueError(
                    f"Could not determine currency for {ticker!r}: offline metadata unavailable "
                    f"and remote lookup failed. Cannot safely convert to {base_currency}."
                )

        if not currency or currency.upper() == base_currency.upper():
            continue

        fx_ticker = f"{currency}{base_currency}=X"
        logger.warning(
            "Notice: %s is priced in %s. Prices converted to %s using daily %s rates.",
            ticker,
            currency,
            base_currency,
            fx_ticker,
        )

        try:
            fx_data = fetcher.fetch_history(
                fx_ticker,
                period="max",
                interval="1d",
                start=start_date,
                end=end_date,
            )
            if fx_data.empty:
                raise ValueError(f"FX data for {fx_ticker} is empty.")
            fx_series = fx_data["Close"]
        except Exception as exc:
            if isinstance(exc, ValueError) and "is empty" in str(exc):
                raise
            raise ValueError(
                f"Failed to download FX data for {fx_ticker}: {exc}"
            ) from exc

        fx_idx = fx_series.index
        if isinstance(fx_idx, pd.DatetimeIndex) and fx_idx.tz is not None:
            fx_series.index = fx_idx.tz_localize(None)

        # Ensure prices index is also naive if it has timezones
        prices_index = prices.index
        if isinstance(prices_index, pd.DatetimeIndex) and prices_index.tz is not None:
            prices_index = prices_index.tz_localize(None)

        aligned_fx = align_fx_rates(
            fx_series,
            prices_index,
            max_staleness_days=max_fx_staleness_days,
        )

        uncovered = aligned_fx.isna()
        if uncovered.any():
            first_valid = aligned_fx.first_valid_index()
            n = int(uncovered.sum())
            logger.warning(
                "FX data for %s unavailable or older than %s day(s) (first valid %s); "
                "excluding %d row(s) from price history to prevent lookahead or "
                "staleness bias.",
                fx_ticker,
                max_fx_staleness_days,
                first_valid,
                n,
            )
            # Use .values for positional alignment: prices_index may be tz-stripped
            # but has the same length and row order as prices.index.
            rows_to_exclude |= pd.Series(
                uncovered.values, index=prices.index, dtype=bool
            )

        adjusted_prices[ticker] = adjusted_prices[ticker] * aligned_fx

    if rows_to_exclude.any():
        adjusted_prices = adjusted_prices.loc[~rows_to_exclude]
        if adjusted_prices.empty:
            raise ValueError(
                "All rows were excluded due to missing FX data. "
                "Ensure your FX history covers the full prices date range."
            )
    return adjusted_prices


class PriceHistoryError(RuntimeError):
    """Raised when a price history request fails."""


class PriceFetcher(ABC):
    """Abstract base class for price history providers."""

    @abstractmethod
    def fetch_history(
        self,
        ticker: str,
        *,
        period: str,
        interval: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Return a price history for ``ticker``.

        Args:
            ticker: Symbol recognised by the downstream API.
            period: Rolling window used when ``start``/``end`` are omitted.
            interval: Sampling frequency (for example ``"1d"`` or ``"1wk"``).
            start: Optional ISO8601 start date.
            end: Optional ISO8601 end date.

        Returns:
            Price history indexed by timestamp.

        Raises:
            PriceHistoryError: Implementations should wrap provider-specific
                failures in :class:`PriceHistoryError` for consistency.
        """

        raise NotImplementedError


class DuckDBCachedPriceFetcher(PriceFetcher):
    """A caching decorator for PriceFetcher that uses DuckDB.

    Data is stored in a local DuckDB file and is considered fresh for 24 hours.
    When no explicit path is provided, the cache lives under
    ``data/cache/pysharpe_cache.db``.
    """

    def __init__(self, fetcher: PriceFetcher, db_path: str | None = None) -> None:
        self.fetcher = fetcher
        self.db_path = db_path or _default_duckdb_cache_path()
        self._mem_conn = None
        if self.db_path == ":memory:":
            duckdb = self._lazy_module()
            self._mem_conn = duckdb.connect(":memory:")
        self._init_db()

    @contextlib.contextmanager
    def _get_connection(self):
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            duckdb = self._lazy_module()
            with duckdb.connect(self.db_path) as conn:
                yield conn

    def _lazy_module(self):
        try:
            import duckdb
        except ImportError as exc:
            raise PriceHistoryError(
                "duckdb must be installed to use DuckDBCachedPriceFetcher."
            ) from exc
        return duckdb

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_metadata (
                    cache_key VARCHAR PRIMARY KEY,
                    ticker VARCHAR,
                    fetch_time TIMESTAMP,
                    stored_columns VARCHAR
                )
            """)
            conn.execute(
                "ALTER TABLE cache_metadata ADD COLUMN IF NOT EXISTS stored_columns VARCHAR"
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cached_prices (
                    cache_key VARCHAR,
                    date_val TIMESTAMP WITH TIME ZONE,
                    open_val DOUBLE,
                    high_val DOUBLE,
                    low_val DOUBLE,
                    close_val DOUBLE,
                    volume_val DOUBLE,
                    dividends_val DOUBLE,
                    stock_splits_val DOUBLE
                )
            """)

    def _generate_key(
        self,
        ticker: str,
        period: str,
        interval: str,
        start: str | None,
        end: str | None,
    ) -> str:
        params = {
            "ticker": ticker,
            "period": period or "",
            "interval": interval,
            "start": start or "",
            "end": end or "",
        }
        key_string = json.dumps(params, sort_keys=True)
        return hashlib.sha256(key_string.encode()).hexdigest()

    def clear_cache(self) -> None:
        """Clear all cached prices from the DuckDB file."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM cached_prices")
            conn.execute("DELETE FROM cache_metadata")
            logger.info("DuckDB cache cleared.")

    def fetch_history(
        self,
        ticker: str,
        *,
        period: str,
        interval: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        cache_key = self._generate_key(ticker, period, interval, start, end)

        with self._get_connection() as conn:
            # Check if cache is valid (< 24 hours old)
            query = """
                SELECT fetch_time, stored_columns FROM cache_metadata
                WHERE cache_key = ? AND fetch_time >= CURRENT_TIMESTAMP - INTERVAL '24' HOUR
            """
            result = conn.execute(query, [cache_key]).fetchone()

            if result:
                logger.info("Cache hit for %s", ticker)
                stored_meta = None
                if len(result) > 1 and result[1]:
                    try:
                        stored_meta = json.loads(result[1])
                    except Exception:
                        pass

                df = conn.execute(
                    """
                    SELECT date_val AS "Date", open_val AS "Open", high_val AS "High",
                           low_val AS "Low", close_val AS "Close", volume_val AS "Volume",
                           dividends_val AS "Dividends", stock_splits_val AS "Stock Splits"
                    FROM cached_prices
                    WHERE cache_key = ?
                    ORDER BY date_val
                """,
                    [cache_key],
                ).df()

                if not df.empty:
                    df.set_index("Date", inplace=True)
                    if stored_meta and "index_name" in stored_meta:
                        df.index.name = stored_meta["index_name"]
                    idx = df.index
                    if isinstance(idx, pd.DatetimeIndex):
                        if idx.tz is None:
                            df.index = idx.tz_localize("UTC")
                        else:
                            df.index = idx.tz_convert("UTC")
                    if stored_meta and "columns" in stored_meta:
                        cols_to_keep = [
                            c for c in stored_meta["columns"] if c in df.columns
                        ]
                        if cols_to_keep:
                            df = df[cols_to_keep]
                    else:
                        df = df.dropna(axis=1, how="all")
                    return df

            logger.info("Cache miss or expired for %s", ticker)

            # Fetch fresh data
            df = self.fetcher.fetch_history(
                ticker=ticker, period=period, interval=interval, start=start, end=end
            )

            if df.empty:
                return df

            # Ensure incoming index is UTC to avoid timezone issues when querying back from DuckDB
            if isinstance(df.index, pd.DatetimeIndex):
                if df.index.tz is not None:
                    df.index = df.index.tz_convert("UTC")
                else:
                    df.index = df.index.tz_localize("UTC")

            # Store in cache
            conn.execute("DELETE FROM cache_metadata WHERE cache_key = ?", [cache_key])
            conn.execute("DELETE FROM cached_prices WHERE cache_key = ?", [cache_key])

            stored_meta = json.dumps(
                {
                    "columns": list(df.columns),
                    "index_name": df.index.name,
                }
            )
            conn.execute(
                """
                INSERT INTO cache_metadata (cache_key, ticker, fetch_time, stored_columns)
                VALUES (?, ?, CURRENT_TIMESTAMP, ?)
            """,
                [cache_key, ticker, stored_meta],
            )

            df_to_store = df.copy()
            orig_index_name = df_to_store.index.name
            df_to_store = df_to_store.reset_index()

            # Handle reset_index naming:
            # When index has no name, reset_index produces column named "index".
            if orig_index_name is None and "index" in df_to_store.columns:
                df_to_store = df_to_store.rename(columns={"index": "date_val"})
            elif orig_index_name is not None and orig_index_name in df_to_store.columns:
                df_to_store = df_to_store.rename(columns={orig_index_name: "date_val"})
            elif "Date" in df_to_store.columns:
                df_to_store = df_to_store.rename(columns={"Date": "date_val"})

            col_map = {
                "Open": "open_val",
                "High": "high_val",
                "Low": "low_val",
                "Close": "close_val",
                "Volume": "volume_val",
                "Dividends": "dividends_val",
                "Stock Splits": "stock_splits_val",
            }
            df_to_store = df_to_store.rename(columns=col_map)
            df_to_store["cache_key"] = cache_key

            # Fill missing schema columns with None (DuckDB NULL), NEVER 0.0
            for col in [
                "open_val",
                "high_val",
                "low_val",
                "close_val",
                "volume_val",
                "dividends_val",
                "stock_splits_val",
            ]:
                if col not in df_to_store.columns:
                    df_to_store[col] = None

            conn.register("temp_df", df_to_store)
            conn.execute("""
                INSERT INTO cached_prices
                SELECT cache_key, date_val, open_val, high_val, low_val, close_val, volume_val, dividends_val, stock_splits_val
                FROM temp_df
            """)

            return df


class YFinancePriceFetcher(PriceFetcher):
    """yfinance-backed fetcher with thin logging and validation.

    Example:
        >>> from pysharpe.data.fetcher import YFinancePriceFetcher
        >>> fetcher = YFinancePriceFetcher({"auto_adjust": True})
        >>> isinstance(fetcher, YFinancePriceFetcher)
        True
    """

    def __init__(self, history_kwargs: dict[str, object] | None = None) -> None:
        # Default to auto_adjust=True so that the returned `Close` column
        # is already adjusted for dividends and stock splits.  This ensures
        # all downstream return calculations (portfolio_optimization,
        # sharpe_optimizer, visualization) use adjusted prices.
        self._history_overrides = history_kwargs or {"auto_adjust": True}

    def _lazy_module(self):
        try:
            import yfinance as yf  # type: ignore
        except ImportError as exc:
            raise PriceHistoryError(
                "yfinance must be installed to download market data."
            ) from exc
        return yf

    def fetch_history(
        self,
        ticker: str,
        *,
        period: str,
        interval: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Download price data for ``ticker`` using yfinance.

        Args:
            ticker: Symbol to request.
            period: Rolling window requested when explicit dates are missing.
            interval: Sampling frequency for the returned data.
            start: Optional start date in ISO format.
            end: Optional end date in ISO format.

        Returns:
            DataFrame indexed by timestamp with pricing columns provided by
            `yfinance`.

        Raises:
            PriceHistoryError: If the download fails or returns an empty frame.

        Example:
            >>> from pysharpe.data.fetcher import YFinancePriceFetcher
            >>> fetcher = YFinancePriceFetcher()
            >>> fetcher.fetch_history  # doctest: +ELLIPSIS
            <bound method ...>
        """

        yf = self._lazy_module()
        request_payload: dict[str, object] = {"interval": interval}
        if start:
            request_payload["start"] = start
        if end:
            request_payload["end"] = end
        if not start and not end:
            request_payload["period"] = period

        request_payload.update(self._history_overrides)

        logger.info("Fetching history for %s", ticker)

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                history = yf.Ticker(ticker).history(**request_payload)
            except Exception as exc:  # pragma: no cover - network issues
                if attempt == max_attempts:
                    raise PriceHistoryError(
                        f"Failed to download history for {ticker} after {max_attempts} attempts: {exc}"
                    ) from exc

                delay = attempt * 2
                logger.warning(
                    "Attempt %d/%d failed for %s: %s. Retrying in %d seconds...",
                    attempt,
                    max_attempts,
                    ticker,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            if history.empty:
                if attempt == max_attempts:
                    raise PriceHistoryError(f"No data returned for {ticker}")
                delay = attempt * 2
                logger.warning(
                    "Attempt %d/%d returned empty DataFrame for %s. Retrying in %d seconds...",
                    attempt,
                    max_attempts,
                    ticker,
                    delay,
                )
                time.sleep(delay)
                continue

            return history
