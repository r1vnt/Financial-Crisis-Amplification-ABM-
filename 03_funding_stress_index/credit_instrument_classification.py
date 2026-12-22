from __future__ import annotations

import pandas as pd
import polars as pl

CDS_INDEX_TICKERS = {
    "CDX IG CDSI GEN 5Y CORP",
    "CDX HY CDSI GEN 5Y SPRD CORP",
    "ITRX EUR CDSI GEN 5Y CORP",
    "ITRX XOVER CDSI GEN 5Y CORP",
    "SNRFIN CDSI GEN 5Y CORP",
}

SOVEREIGN_CDS_TICKERS = {
    "UK CDS USD SR 5Y D14 CORP",
}

BANK_CDS_TICKERS = {
    "JPMCC CDS USD SR 5Y D14 CORP",
    "BOFA CDS USD SR 5Y D14 CORP",
    "CINC CDS USD SR 5Y D14 CORP",
    "WELLFARGO CDS USD SR 5Y D14 CORP",
    "GS CDS USD SR 5Y D14 CORP",
    "MS CDS USD SR 5Y D14 CORP",
    "DB CDS EUR SR 5Y D14 CORP",
    "BARCLAY CDS EUR SR 5Y D14 CORP",
    "UBS AG CDS EUR SR 5Y D14 CORP",
    "BNP CDS EUR SR 5Y D14 CORP",
}

OAS_TICKERS = {
    "USOAIGTO INDEX",
    "BCBAOAS INDEX",
    "EUOAIGTO INDEX",
    "LP01OAS INDEX",
    "LUACOAS INDEX",
    "LF98OAS INDEX",
}

CREDIT_TOTAL_RETURN_TICKERS = {
    "LECPTREU INDEX",
    "LF98TRUU INDEX",
    "LG30TRUU INDEX",
    "LUACTRUU INDEX",
}

# pre-compiled unified hash maps for o(1) vectorised mappings
_MASTER_CDS_SET = CDS_INDEX_TICKERS | BANK_CDS_TICKERS | SOVEREIGN_CDS_TICKERS
_MASTER_TICKER_MAP = {
    **{t: "credit_default_swap" for t in _MASTER_CDS_SET},
    **{t: "credit_stress" for t in OAS_TICKERS},
    **{t: "credit_index_loss_stress" for t in CREDIT_TOTAL_RETURN_TICKERS},
}

# lists for native rust-backed polars expressions
_CDS_LIST = list(_MASTER_CDS_SET)
_OAS_LIST = list(OAS_TICKERS)
_CREDIT_TR_LIST = list(CREDIT_TOTAL_RETURN_TICKERS)


def normalise_ticker(value: str) -> str:
    return " ".join(str(value).upper().strip().split())


def is_cds_index(ticker: str) -> bool:
    return normalise_ticker(ticker) in CDS_INDEX_TICKERS


def is_bank_cds(ticker: str) -> bool:
    return normalise_ticker(ticker) in BANK_CDS_TICKERS


def is_allowed_cds(ticker: str) -> bool:
    norm = normalise_ticker(ticker)
    return norm in _MASTER_CDS_SET


def is_oas(ticker: str) -> bool:
    return normalise_ticker(ticker) in OAS_TICKERS


def classify_credit_ticker(ticker: str) -> str | None:
    return _MASTER_TICKER_MAP.get(normalise_ticker(ticker))


def classify_credit_series_vectorised(series: pd.Series) -> pd.Series:
    """Vectorised Pandas mapping bypassing row-by-row interpreter overhead."""
    cleaned = series.str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
    return cleaned.map(_MASTER_TICKER_MAP)


def classify_credit_polars_expr(col_name: str = "ticker") -> pl.Expr:
    """Lightning-fast Rust-backed Polars expression for dataframe pipelines."""
    cleaned = pl.col(col_name).str.to_uppercase().str.strip_chars().str.replace_all(r"\s+", " ")
    return (
        pl.when(cleaned.is_in(_CDS_LIST))
        .then(pl.lit("credit_default_swap"))
        .when(cleaned.is_in(_OAS_LIST))
        .then(pl.lit("credit_stress"))
        .when(cleaned.is_in(_CREDIT_TR_LIST))
        .then(pl.lit("credit_index_loss_stress"))
        .otherwise(None)
    )