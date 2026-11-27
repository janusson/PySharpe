from __future__ import annotations

import json

from pysharpe import cli


def test_cli_init(tmp_path, capsys):
    exit_code = cli.main(["init", "--dir", str(tmp_path)])
    assert exit_code == 0

    assert (tmp_path / "data" / "portfolios").exists()
    assert (tmp_path / "data" / "prices").exists()
    assert (tmp_path / "data" / "exports").exists()

    config_path = tmp_path / "portfolio_config.json"
    assert config_path.exists()

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_data["account_type"] == "NON_REG"

    out = capsys.readouterr().out
    assert "Initialized PySharpe workspace" in out


def test_cli_cache_clear(monkeypatch, capsys):
    cleared = []

    class FakeFetcher:
        def clear_cache(self):
            cleared.append(True)

    monkeypatch.setattr(
        "pysharpe.data.fetcher.DuckDBCachedPriceFetcher.clear_cache",
        lambda self: cleared.append(True),
    )

    exit_code = cli.main(["cache", "--clear"])
    assert exit_code == 0
    assert cleared == [True]

    out = capsys.readouterr().out
    assert "DuckDB cache cleared" in out


def test_cli_cache_no_action(capsys):
    exit_code = cli.main(["cache"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "No action specified" in out
