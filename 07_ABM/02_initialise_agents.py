from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

try:
    core_fsi_inputs_module = import_module("03_funding_stress_index.01_get_FSI_core_inputs")
except ModuleNotFoundError:
    core_fsi_inputs_module = import_module("funding_stress_index.01_get_FSI_core_inputs")
DEFAULT_OUTPUT_ROOT = core_fsi_inputs_module.DEFAULT_OUTPUT_ROOT


ABM_MASTER_STATE_PANEL_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_master_state_panel.csv"
ABM_ASSET_CLASS_LOOKUP_FILE = DEFAULT_OUTPUT_ROOT / "40_abm_asset_class_constraint_lookup.csv"
INITIAL_AGENT_BALANCE_SHEETS_FILE = DEFAULT_OUTPUT_ROOT / "42_initial_agent_balance_sheets.csv"
REDUCED_FORM_MECHANISMS_FILE = DEFAULT_OUTPUT_ROOT / "42_reduced_form_mechanisms.csv"
BILATERAL_EXPOSURE_NETWORK_FILE = DEFAULT_OUTPUT_ROOT / "42_bilateral_exposure_network.csv"
AGENT_PARAMETER_MANIFEST_FILE = DEFAULT_OUTPUT_ROOT / "43_agent_parameter_manifest.csv"
AGENT_INITIALISATION_SUMMARY_FILE = DEFAULT_OUTPUT_ROOT / "43_agent_initialisation_summary.csv"
AGENT_INITIALISATION_VALIDATION_FILE = DEFAULT_OUTPUT_ROOT / "43_agent_initialisation_validation.csv"

ASSET_CLASSES = ["credit_sensitive_asset","financial_sector_equity_asset","real_estate_collateral_sensitive_asset","broad_risky_asset","safe_asset","liquidity_sensitive_etf_market_dislocation_asset",]
DEFAULT_INITIAL_ASSET_PRICES = {asset_id: 100.0 for asset_id in ASSET_CLASSES}
ACTIVE_AGENT_GROUPS = ["leveraged_financial_institution", "investment_fund", "liquidity_provider"]
REDUCED_FORM_AGENT_GROUPS = ["funding_provider", "policy_authority", "fundamental_investor"]
STRATEGY_TYPES = ["conservative","constraint_driven","yield_seeking","liquidity_hoarding","stabilising_fundamental",]

@dataclass
class AgentTemplate:

    agent_class: str
    agent_group: str
    agent_role: str
    is_active_trading_agent: int
    representative_count: int
    balance_sheet_size_mean: float
    balance_sheet_size_sigma: float
    target_leverage: float
    max_leverage: float
    short_term_funding_share: float
    long_term_debt_share: float
    cash_buffer_target: float
    risk_tolerance: float
    liquidation_sensitivity: float
    public_signal_weight_lambda: float
    private_signal_weight: float
    liquidity_hoarding_sensitivity: float
    stabilising_demand_capacity: float
    funding_supply_capacity: float
    policy_support_capacity: float
    price_impact_absorption_capacity: float
    bilateral_lending_capacity_share: float
    network_lending_weight: float
    strategy_type: str
    portfolio_weights: dict[str, float]
    agent_group_label: str = ""
    mechanism_type: str = ""
    repo_funding_share: float = 0.55
    interbank_funding_share: float = 0.25
    wholesale_funding_share: float = 0.20


INDIVIDUAL_PARAMETER_DISPERSION = {"target_leverage": 0.06,"risk_tolerance": 0.08,"liquidation_sensitivity": 0.08,"public_signal_weight_lambda": 0.06,"liquidity_hoarding_sensitivity": 0.08,}
PORTFOLIO_DIRICHLET_CONCENTRATION = 120.0
FUNDING_MIX_DIRICHLET_CONCENTRATION = 100.0


def load_abm_master_state_panel(input_root: str | Path = DEFAULT_OUTPUT_ROOT, date_col: str = "Dates",) -> pd.DataFrame | None:

    input_root = Path(input_root).expanduser()
    path = input_root / ABM_MASTER_STATE_PANEL_FILE.name

    if not path.exists():
        print(f"Optional ABM master state panel not found: {path}")
        return None

    panel = pd.read_csv(path)

    if date_col in panel.columns:
        panel[date_col] = pd.to_datetime(panel[date_col], errors="coerce")
        panel = panel[panel[date_col].notna()].copy()
        panel = panel.sort_values(date_col)

    print(f"Loaded ABM master state panel: {path}")

    return panel


def load_initial_asset_prices(input_root: str | Path,initial_date: object,date_col: str = "Dates",) -> dict[str, float]:
    """Load canonical base prices from the asset target lookup."""

    path = Path(input_root).expanduser() / ABM_ASSET_CLASS_LOOKUP_FILE.name
    if not path.exists():
        raise FileNotFoundError(f"Required ABM asset lookup not found: {path}")
    lookup = pd.read_csv(path)
    required = {date_col, "asset_id", "base_price"}
    if not required.issubset(lookup.columns):
        raise ValueError(f"Asset lookup is missing columns: {sorted(required.difference(lookup.columns))}")
    lookup[date_col] = pd.to_datetime(lookup[date_col], errors="coerce")
    selected_date = pd.Timestamp(initial_date)
    local = lookup.loc[lookup[date_col].eq(selected_date), ["asset_id", "base_price"]].copy()
    if local.empty:
        raise ValueError(f"No asset targets are available on initial date {selected_date.date()}.")
    if local["asset_id"].duplicated().any():
        raise ValueError("Initial asset lookup contains duplicate asset_id rows.")
    prices = pd.to_numeric(local.set_index("asset_id")["base_price"], errors="coerce").to_dict()
    missing = [asset_id for asset_id in ASSET_CLASSES if asset_id not in prices]
    invalid = [asset_id for asset_id in ASSET_CLASSES if asset_id in prices and (not np.isfinite(prices[asset_id]) or prices[asset_id] <= 0)]
    if missing or invalid:
        raise ValueError(f"Invalid initial asset prices. Missing={missing}, invalid={invalid}")
    return {asset_id: float(prices[asset_id]) for asset_id in ASSET_CLASSES}


def get_initial_simulation_state(master_state_panel: pd.DataFrame | None,date_col: str = "Dates",) -> dict[str, object]:

    if master_state_panel is None or master_state_panel.empty:
        return {"initial_date": pd.NaT,"initial_tick": 0,"initial_threshold_regime": "unknown","initial_constraint_state": "unknown","initial_public_crisis_probability": 0.0,}

    first_row = master_state_panel.iloc[0]

    public_probability = pd.to_numeric(first_row.get("public_crisis_probability", 0.0), errors="coerce")
    if not np.isfinite(public_probability):
        public_probability = 0.0
    return {"initial_date": first_row.get(date_col, pd.NaT),"initial_tick": int(first_row.get("abm_tick", first_row.get("tick_id", 0))),"initial_threshold_regime": first_row.get("threshold_regime", "unknown"),"initial_constraint_state": first_row.get("abm_constraint_state", "unknown"),"initial_public_crisis_probability": float(np.clip(public_probability, 0.0, 1.0)),}


def normalise_portfolio_weights(weights: dict[str, float],) -> dict[str, float]:

    clean_weights = {asset_class: max(0.0, float(weights.get(asset_class, 0.0))) for asset_class in ASSET_CLASSES}

    total = sum(clean_weights.values())

    if total <= 0:
        clean_weights["safe_asset"] = 1.0
        total = 1.0

    return {asset_class: value / total for asset_class, value in clean_weights.items()}


def draw_bounded_parameter(base_value: float,relative_sigma: float,lower: float,upper: float,rng: np.random.Generator,) -> float:
    if relative_sigma <= 0 or base_value == 0:
        return float(np.clip(base_value, lower, upper))
    return float(np.clip(rng.normal(base_value, abs(base_value) * relative_sigma), lower, upper))


def draw_compositional_weights(base_weights: dict[str, float],keys: list[str],concentration: float,rng: np.random.Generator,) -> dict[str, float]:
    base = np.array([max(0.0, float(base_weights.get(key, 0.0))) for key in keys], dtype=float)
    if base.sum() <= 0:
        return {key: 0.0 for key in keys}
    base /= base.sum()
    positive = base > 0
    draw = np.zeros_like(base)
    draw[positive] = rng.dirichlet(np.maximum(base[positive] * concentration, 0.25))
    return {key: float(value) for key, value in zip(keys, draw)}


def get_agent_group_label(agent_group: str) -> str:
    return {
        "leveraged_financial_institution": "Leveraged Financial Institution",
        "investment_fund": "Investment Fund",
        "liquidity_provider": "Liquidity Provider",
        "funding_provider": "Funding Provider",
        "policy_authority": "Policy Authority",
        "fundamental_investor": "Fundamental Investor",
    }[agent_group]


def get_agent_templates() -> list[AgentTemplate]:

    return [
        AgentTemplate(
            agent_class="Commercial Bank",
            agent_group="leveraged_financial_institution",
            agent_role="active_balance_sheet_agent",
            is_active_trading_agent=1,
            representative_count=20,
            balance_sheet_size_mean=1200.0,
            balance_sheet_size_sigma=0.35,
            target_leverage=10.0,
            max_leverage=14.0,
            short_term_funding_share=0.30,
            long_term_debt_share=0.60,
            cash_buffer_target=0.08,
            risk_tolerance=0.45,
            liquidation_sensitivity=0.50,
            public_signal_weight_lambda=0.65,
            private_signal_weight=0.35,
            liquidity_hoarding_sensitivity=0.55,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.05,
            bilateral_lending_capacity_share=0.90,
            network_lending_weight=1.20,
            repo_funding_share=0.30,
            interbank_funding_share=0.45,
            wholesale_funding_share=0.25,
            strategy_type="constraint_driven",
            portfolio_weights={
                "credit_sensitive_asset": 0.30,
                "financial_sector_equity_asset": 0.10,
                "real_estate_collateral_sensitive_asset": 0.25,
                "broad_risky_asset": 0.15,
                "safe_asset": 0.15,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.05,
            },
        ),
        AgentTemplate(
            agent_class="Shadow Bank",
            agent_group="leveraged_financial_institution",
            agent_role="active_balance_sheet_agent",
            is_active_trading_agent=1,
            representative_count=15,
            balance_sheet_size_mean=750.0,
            balance_sheet_size_sigma=0.45,
            target_leverage=14.0,
            max_leverage=20.0,
            short_term_funding_share=0.55,
            long_term_debt_share=0.35,
            cash_buffer_target=0.05,
            risk_tolerance=0.70,
            liquidation_sensitivity=0.80,
            public_signal_weight_lambda=0.55,
            private_signal_weight=0.45,
            liquidity_hoarding_sensitivity=0.65,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.03,
            bilateral_lending_capacity_share=0.65,
            network_lending_weight=0.70,
            repo_funding_share=0.65,
            interbank_funding_share=0.10,
            wholesale_funding_share=0.25,
            strategy_type="yield_seeking",
            portfolio_weights={
                "credit_sensitive_asset": 0.25,
                "financial_sector_equity_asset": 0.10,
                "real_estate_collateral_sensitive_asset": 0.30,
                "broad_risky_asset": 0.15,
                "safe_asset": 0.05,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.15,
            },
        ),
        AgentTemplate(
            agent_class="Broker-Dealer",
            agent_group="leveraged_financial_institution",
            agent_role="active_balance_sheet_agent",
            is_active_trading_agent=1,
            representative_count=10,
            balance_sheet_size_mean=900.0,
            balance_sheet_size_sigma=0.40,
            target_leverage=12.0,
            max_leverage=18.0,
            short_term_funding_share=0.50,
            long_term_debt_share=0.40,
            cash_buffer_target=0.06,
            risk_tolerance=0.60,
            liquidation_sensitivity=0.65,
            public_signal_weight_lambda=0.60,
            private_signal_weight=0.40,
            liquidity_hoarding_sensitivity=0.60,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.20,
            bilateral_lending_capacity_share=0.85,
            network_lending_weight=1.00,
            repo_funding_share=0.55,
            interbank_funding_share=0.20,
            wholesale_funding_share=0.25,
            strategy_type="constraint_driven",
            portfolio_weights={
                "credit_sensitive_asset": 0.15,
                "financial_sector_equity_asset": 0.20,
                "real_estate_collateral_sensitive_asset": 0.10,
                "broad_risky_asset": 0.25,
                "safe_asset": 0.15,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.15,
            },
        ),
        AgentTemplate(
            agent_class="Insurer",
            agent_group="leveraged_financial_institution",
            agent_role="active_balance_sheet_agent",
            is_active_trading_agent=1,
            representative_count=8,
            balance_sheet_size_mean=1000.0,
            balance_sheet_size_sigma=0.30,
            target_leverage=5.0,
            max_leverage=8.0,
            short_term_funding_share=0.10,
            long_term_debt_share=0.70,
            cash_buffer_target=0.10,
            risk_tolerance=0.35,
            liquidation_sensitivity=0.35,
            public_signal_weight_lambda=0.70,
            private_signal_weight=0.30,
            liquidity_hoarding_sensitivity=0.40,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.05,
            bilateral_lending_capacity_share=0.90,
            network_lending_weight=1.10,
            repo_funding_share=0.05,
            interbank_funding_share=0.10,
            wholesale_funding_share=0.85,
            strategy_type="conservative",
            portfolio_weights={
                "credit_sensitive_asset": 0.35,
                "financial_sector_equity_asset": 0.10,
                "real_estate_collateral_sensitive_asset": 0.15,
                "broad_risky_asset": 0.10,
                "safe_asset": 0.25,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.05,
            },
        ),
        AgentTemplate(
            agent_class="Investment Fund",
            agent_group="investment_fund",
            agent_role="active_portfolio_agent",
            is_active_trading_agent=1,
            representative_count=25,
            balance_sheet_size_mean=450.0,
            balance_sheet_size_sigma=0.55,
            target_leverage=1.5,
            max_leverage=3.0,
            short_term_funding_share=0.05,
            long_term_debt_share=0.10,
            cash_buffer_target=0.06,
            risk_tolerance=0.65,
            liquidation_sensitivity=0.70,
            public_signal_weight_lambda=0.50,
            private_signal_weight=0.50,
            liquidity_hoarding_sensitivity=0.45,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.00,
            bilateral_lending_capacity_share=0.55,
            network_lending_weight=0.50,
            repo_funding_share=0.40,
            interbank_funding_share=0.00,
            wholesale_funding_share=0.60,
            strategy_type="yield_seeking",
            portfolio_weights={
                "credit_sensitive_asset": 0.15,
                "financial_sector_equity_asset": 0.20,
                "real_estate_collateral_sensitive_asset": 0.10,
                "broad_risky_asset": 0.30,
                "safe_asset": 0.10,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.15,
            },
        ),
        AgentTemplate(
            agent_class="Liquidity Provider",
            agent_group="liquidity_provider",
            agent_role="active_market_absorption_agent",
            is_active_trading_agent=1,
            representative_count=8,
            balance_sheet_size_mean=350.0,
            balance_sheet_size_sigma=0.40,
            target_leverage=3.0,
            max_leverage=6.0,
            short_term_funding_share=0.20,
            long_term_debt_share=0.35,
            cash_buffer_target=0.18,
            risk_tolerance=0.55,
            liquidation_sensitivity=0.25,
            public_signal_weight_lambda=0.60,
            private_signal_weight=0.40,
            liquidity_hoarding_sensitivity=0.35,
            stabilising_demand_capacity=0.10,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.50,
            bilateral_lending_capacity_share=0.70,
            network_lending_weight=0.80,
            repo_funding_share=0.35,
            interbank_funding_share=0.15,
            wholesale_funding_share=0.50,
            strategy_type="stabilising_fundamental",
            portfolio_weights={
                "credit_sensitive_asset": 0.10,
                "financial_sector_equity_asset": 0.10,
                "real_estate_collateral_sensitive_asset": 0.10,
                "broad_risky_asset": 0.20,
                "safe_asset": 0.30,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.20,
            },
        ),
        AgentTemplate(
            agent_class="Funding Provider",
            agent_group="funding_provider",
            agent_role="reduced_form_funding_channel",
            is_active_trading_agent=0,
            representative_count=6,
            balance_sheet_size_mean=1500.0,
            balance_sheet_size_sigma=0.25,
            target_leverage=4.0,
            max_leverage=7.0,
            short_term_funding_share=0.00,
            long_term_debt_share=0.40,
            cash_buffer_target=0.25,
            risk_tolerance=0.40,
            liquidation_sensitivity=0.10,
            public_signal_weight_lambda=0.75,
            private_signal_weight=0.25,
            liquidity_hoarding_sensitivity=0.75,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=1.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.00,
            bilateral_lending_capacity_share=0.00,
            network_lending_weight=0.00,
            repo_funding_share=0.00,
            interbank_funding_share=0.00,
            wholesale_funding_share=0.00,
            strategy_type="liquidity_hoarding",
            portfolio_weights={
                "credit_sensitive_asset": 0.10,
                "financial_sector_equity_asset": 0.05,
                "real_estate_collateral_sensitive_asset": 0.05,
                "broad_risky_asset": 0.05,
                "safe_asset": 0.70,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.05,
            },
        ),
        AgentTemplate(
            agent_class="Policy Authority",
            agent_group="policy_authority",
            agent_role="reduced_form_counterfactual_channel",
            is_active_trading_agent=0,
            representative_count=1,
            balance_sheet_size_mean=5000.0,
            balance_sheet_size_sigma=0.00,
            target_leverage=1.0,
            max_leverage=1.0,
            short_term_funding_share=0.00,
            long_term_debt_share=0.00,
            cash_buffer_target=1.00,
            risk_tolerance=1.00,
            liquidation_sensitivity=0.00,
            public_signal_weight_lambda=1.00,
            private_signal_weight=0.00,
            liquidity_hoarding_sensitivity=0.00,
            stabilising_demand_capacity=0.00,
            funding_supply_capacity=0.00,
            policy_support_capacity=1.00,
            price_impact_absorption_capacity=0.00,
            bilateral_lending_capacity_share=0.00,
            network_lending_weight=0.00,
            repo_funding_share=0.00,
            interbank_funding_share=0.00,
            wholesale_funding_share=0.00,
            strategy_type="stabilising_fundamental",
            portfolio_weights={
                "credit_sensitive_asset": 0.00,
                "financial_sector_equity_asset": 0.00,
                "real_estate_collateral_sensitive_asset": 0.00,
                "broad_risky_asset": 0.00,
                "safe_asset": 1.00,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.00,
            },
        ),
        AgentTemplate(
            agent_class="Fundamental Investor",
            agent_group="fundamental_investor",
            agent_role="reduced_form_stabilising_demand_channel",
            is_active_trading_agent=0,
            representative_count=10,
            balance_sheet_size_mean=600.0,
            balance_sheet_size_sigma=0.45,
            target_leverage=1.0,
            max_leverage=2.0,
            short_term_funding_share=0.00,
            long_term_debt_share=0.05,
            cash_buffer_target=0.35,
            risk_tolerance=0.75,
            liquidation_sensitivity=0.15,
            public_signal_weight_lambda=0.35,
            private_signal_weight=0.65,
            liquidity_hoarding_sensitivity=0.25,
            stabilising_demand_capacity=0.80,
            funding_supply_capacity=0.00,
            policy_support_capacity=0.00,
            price_impact_absorption_capacity=0.25,
            bilateral_lending_capacity_share=0.00,
            network_lending_weight=0.00,
            repo_funding_share=0.00,
            interbank_funding_share=0.00,
            wholesale_funding_share=0.00,
            strategy_type="stabilising_fundamental",
            portfolio_weights={
                "credit_sensitive_asset": 0.15,
                "financial_sector_equity_asset": 0.15,
                "real_estate_collateral_sensitive_asset": 0.10,
                "broad_risky_asset": 0.25,
                "safe_asset": 0.30,
                "liquidity_sensitive_etf_market_dislocation_asset": 0.05,
            },
        ),
    ]


def draw_balance_sheet_size(template: AgentTemplate,rng: np.random.Generator,) -> float:


    if template.balance_sheet_size_sigma <= 0:
        return float(template.balance_sheet_size_mean)

    mean_log = np.log(template.balance_sheet_size_mean) - 0.5 * template.balance_sheet_size_sigma ** 2

    return float(rng.lognormal(mean=mean_log, sigma=template.balance_sheet_size_sigma))


def build_single_agent(template: AgentTemplate,local_index: int,global_index: int,rng: np.random.Generator,initial_state: dict[str, object],asset_prices: dict[str, float],) -> dict[str, object]:

    portfolio_weights = draw_compositional_weights(normalise_portfolio_weights(template.portfolio_weights),ASSET_CLASSES,PORTFOLIO_DIRICHLET_CONCENTRATION,rng,)
    funding_mix = draw_compositional_weights({"repo": template.repo_funding_share,"interbank": template.interbank_funding_share,"wholesale": template.wholesale_funding_share,},["repo", "interbank", "wholesale"],FUNDING_MIX_DIRICHLET_CONCENTRATION,rng,)
    target_leverage = draw_bounded_parameter(template.target_leverage,INDIVIDUAL_PARAMETER_DISPERSION["target_leverage"],1.0,max(1.0, 0.95 * template.max_leverage),rng,)
    risk_tolerance = draw_bounded_parameter(template.risk_tolerance,INDIVIDUAL_PARAMETER_DISPERSION["risk_tolerance"],0.01,1.0,rng,)
    liquidation_sensitivity = draw_bounded_parameter(template.liquidation_sensitivity,INDIVIDUAL_PARAMETER_DISPERSION["liquidation_sensitivity"],0.0,1.0,rng,)
    public_signal_weight = draw_bounded_parameter(template.public_signal_weight_lambda,INDIVIDUAL_PARAMETER_DISPERSION["public_signal_weight_lambda"],0.0,1.0,rng,)
    liquidity_hoarding_sensitivity = draw_bounded_parameter(template.liquidity_hoarding_sensitivity,INDIVIDUAL_PARAMETER_DISPERSION["liquidity_hoarding_sensitivity"],0.0,1.0,rng,)

    total_assets = draw_balance_sheet_size(template, rng)
    cash = total_assets * template.cash_buffer_target
    invested_assets = total_assets - cash
    equity = total_assets / target_leverage
    liabilities = max(0.0, total_assets - equity)
    short_term_funding = liabilities * template.short_term_funding_share
    long_term_debt = liabilities * template.long_term_debt_share
    other_liabilities = max(0.0, liabilities - short_term_funding - long_term_debt)
    repo_borrowing = short_term_funding * funding_mix["repo"]
    interbank_borrowing = short_term_funding * funding_mix["interbank"]
    wholesale_funding = short_term_funding * funding_mix["wholesale"]

    row = {
        "agent_id": f"A{global_index:04d}","agent_class": template.agent_class,"agent_group": template.agent_group,"agent_group_label": template.agent_group_label or get_agent_group_label(template.agent_group),"mechanism_type": template.mechanism_type or template.agent_role,"is_active_trading_agent": 1,"is_reduced_form_agent": 0,"participates_in_market_clearing": 1,"participates_in_default_engine": 1,"participates_in_bilateral_network": 1,"local_agent_index": local_index,"initial_date": initial_state["initial_date"],"initial_tick": initial_state["initial_tick"],"initial_threshold_regime": initial_state["initial_threshold_regime"],"initial_constraint_state": initial_state["initial_constraint_state"],"strategy_type": template.strategy_type,
        "cash": cash,"total_assets": total_assets,"invested_assets": invested_assets,"liabilities": liabilities,"debt": long_term_debt,"short_term_funding": short_term_funding,"repo_borrowing": repo_borrowing,"interbank_borrowing": interbank_borrowing,"wholesale_funding": wholesale_funding,"other_liabilities": other_liabilities,"equity": equity,"leverage": total_assets / max(equity, 1e-12),"target_leverage": target_leverage,"base_target_leverage": template.target_leverage,"max_leverage": template.max_leverage,"funding_dependence": template.short_term_funding_share,"short_term_funding_dependence": template.short_term_funding_share,"repo_funding_share": funding_mix["repo"],"interbank_funding_share": funding_mix["interbank"],"wholesale_funding_share": funding_mix["wholesale"],"liquidity_buffer_target": template.cash_buffer_target,"cash_buffer_target": template.cash_buffer_target,
        "risk_tolerance": risk_tolerance,"liquidation_sensitivity": liquidation_sensitivity,"public_signal_weight_lambda": public_signal_weight,"private_signal_weight": 1.0 - public_signal_weight,"liquidity_hoarding_sensitivity": liquidity_hoarding_sensitivity,"stabilising_demand_capacity": template.stabilising_demand_capacity,"funding_supply_capacity": template.funding_supply_capacity,"policy_support_capacity": template.policy_support_capacity,"price_impact_absorption_capacity": template.price_impact_absorption_capacity,"bilateral_lending_capacity_share": template.bilateral_lending_capacity_share,"network_lending_weight": template.network_lending_weight,"perceived_crisis_probability": initial_state["initial_public_crisis_probability"],"private_stress_signal": 0.0,"liquidity_pressure": 0.0,"margin_call": 0.0,"constraint_pressure": 0.0,"default_status": 0,"solvency_default_status": 0,"liquidity_default_status": 0,"margin_call_status": 0,"forced_sale_status": 0,
    }

    for asset_class in ASSET_CLASSES:
        weight = portfolio_weights[asset_class]
        value = invested_assets * weight
        price = asset_prices[asset_class]
        row[f"target_weight_{asset_class}"] = weight
        row[f"weight_{asset_class}"] = weight
        row[f"value_{asset_class}"] = value
        row[f"quantity_{asset_class}"] = value / max(price, 1e-12)

    row["repo_lending_assets"] = 0.0
    row["interbank_lending_assets"] = 0.0
    row["bilateral_lending_assets"] = 0.0
    row["reverse_repo_assets"] = 0.0
    row["interbank_loan_assets"] = 0.0
    row["repo_lending_capacity"] = 0.0
    row["interbank_lending_capacity"] = 0.0
    refresh_agent_asset_aggregates(row, asset_prices)
    return row


def refresh_agent_asset_aggregates(row: dict[str, object],asset_prices: dict[str, float],) -> None:
    """Refresh market holdings and accounting aliases after asset reclassification."""

    for asset_class in ASSET_CLASSES:
        value = float(row[f"value_{asset_class}"])
        row[f"quantity_{asset_class}"] = value / max(asset_prices[asset_class], 1e-12)
    market_assets = sum(float(row[f"value_{asset_class}"]) for asset_class in ASSET_CLASSES)
    bilateral = float(row.get("bilateral_lending_assets", 0.0))
    row["invested_assets"] = market_assets + bilateral
    for asset_class in ASSET_CLASSES:
        row[f"weight_{asset_class}"] = float(row[f"value_{asset_class}"]) / max(row["invested_assets"], 1e-12)
    row["weight_bilateral_lending_assets"] = bilateral / max(row["invested_assets"], 1e-12)
    row["safe_assets"] = float(row["value_safe_asset"])
    row["risky_assets"] = market_assets - row["safe_assets"] + bilateral
    row["credit_assets"] = float(row["value_credit_sensitive_asset"])
    row["financial_equity_assets"] = float(row["value_financial_sector_equity_asset"])
    row["collateral_sensitive_assets"] = float(row["value_real_estate_collateral_sensitive_asset"])
    row["broad_risky_assets"] = float(row["value_broad_risky_asset"])
    row["liquidity_sensitive_etf_assets"] = float(row["value_liquidity_sensitive_etf_market_dislocation_asset"])


def build_agent_population(random_seed: int = 42,asset_prices: dict[str, float] | None = None,initial_state: dict[str, object] | None = None,) -> pd.DataFrame:
    """Build active agents only; reduced-form mechanisms are stored separately."""

    asset_prices = DEFAULT_INITIAL_ASSET_PRICES.copy() if asset_prices is None else asset_prices
    if initial_state is None:
        initial_state = {"initial_date": pd.NaT,"initial_tick": 0,"initial_threshold_regime": "unknown","initial_constraint_state": "unknown","initial_public_crisis_probability": 0.0,}
    rng = np.random.default_rng(random_seed)
    rows = []
    global_index = 1
    for template in [item for item in get_agent_templates() if item.is_active_trading_agent == 1]:
        for local_index in range(1, template.representative_count + 1):
            rows.append(build_single_agent(template,local_index,global_index,rng,initial_state,asset_prices,))
            global_index += 1
    return pd.DataFrame(rows)


def build_reduced_form_mechanisms(initial_state: dict[str, object],) -> pd.DataFrame:
    """Create non-trading mechanisms without market holdings or defaultable balance sheets."""

    rows = []
    for index, template in enumerate([item for item in get_agent_templates() if item.is_active_trading_agent == 0], start=1):
        capacity_share = max(
            template.funding_supply_capacity,
            template.policy_support_capacity,
            template.stabilising_demand_capacity,
        )
        effective_capacity = (
            template.representative_count
            * template.balance_sheet_size_mean
            * capacity_share
        )
        row = {"mechanism_id": f"M{index:03d}","agent_class": template.agent_class,"agent_group": template.agent_group,"agent_group_label": template.agent_group_label or get_agent_group_label(template.agent_group),"mechanism_type": template.mechanism_type or template.agent_role,"representative_count": template.representative_count,"is_active_trading_agent": 0,"participates_in_market_clearing": 0,"participates_in_default_engine": 0,"participates_in_bilateral_network": 0,"funding_supply_capacity": template.funding_supply_capacity,"policy_support_capacity": template.policy_support_capacity,"stabilising_demand_capacity": template.stabilising_demand_capacity,"price_impact_absorption_capacity": template.price_impact_absorption_capacity,"effective_capacity": effective_capacity,"public_signal_weight_lambda": template.public_signal_weight_lambda,"private_signal_weight": template.private_signal_weight,"liquidity_hoarding_sensitivity": template.liquidity_hoarding_sensitivity,"initial_date": initial_state["initial_date"],"initial_tick": initial_state["initial_tick"],"perceived_crisis_probability": initial_state["initial_public_crisis_probability"],}
        for asset_class in ASSET_CLASSES:
            row[f"capacity_value_{asset_class}"] = (
                effective_capacity
                * template.portfolio_weights.get(asset_class, 0.0)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_bilateral_exposure_network(agents: pd.DataFrame,asset_prices: dict[str, float],random_seed: int = 43,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Allocate repo and interbank liabilities to real lenders without creating assets."""

    output_agents = agents.copy().reset_index(drop=True)
    rng = np.random.default_rng(random_seed)
    output_agents["bilateral_lending_capacity"] = (
        output_agents["bilateral_lending_capacity_share"]
        * (output_agents["value_credit_sensitive_asset"] + output_agents["value_safe_asset"])
    )
    residual_capacity = output_agents.set_index("agent_id")["bilateral_lending_capacity"].to_dict()
    lender_class = output_agents.set_index("agent_id")["agent_class"].to_dict()
    lender_weight = output_agents.set_index("agent_id")["network_lending_weight"].to_dict()
    interbank_lender_classes = {"Commercial Bank", "Shadow Bank", "Broker-Dealer", "Insurer"}

    demands = []
    for _, borrower in output_agents.iterrows():
        for channel, column in [("repo", "repo_borrowing"), ("interbank", "interbank_borrowing")]:
            amount = float(borrower[column])
            if amount > 1e-12:
                demands.append((amount, borrower["agent_id"], channel))
    demands.sort(reverse=True)

    exposure_rows = []
    exposure_id = 1
    for demand, borrower_id, channel in demands:
        remaining = demand
        while remaining > 1e-9:
            eligible = [
                lender_id for lender_id, capacity in residual_capacity.items()
                if lender_id != borrower_id
                and capacity > 1e-9
                and (channel == "repo" or lender_class[lender_id] in interbank_lender_classes)
            ]
            available = sum(residual_capacity[lender_id] for lender_id in eligible)
            if available + 1e-8 < remaining:
                raise ValueError(
                    f"Insufficient {channel} lender capacity for {borrower_id}: "
                    f"required {remaining:.6f}, available {available:.6f}."
                )
            selection_scores = np.array([
                residual_capacity[lender_id]
                * max(lender_weight[lender_id], 1e-6)
                for lender_id in eligible
            ])
            random_order = rng.choice(
                np.array(eligible, dtype=object),
                size=len(eligible),
                replace=False,
                p=selection_scores / selection_scores.sum(),
            )
            minimum_counterparties = int(rng.integers(3, 7))
            selected = []
            selected_capacity = 0.0
            for lender_id in random_order:
                selected.append(str(lender_id))
                selected_capacity += residual_capacity[str(lender_id)]
                if len(selected) >= minimum_counterparties and selected_capacity + 1e-8 >= remaining:
                    break
            eligible = selected
            scores = np.array([
                residual_capacity[lender_id]
                * max(lender_weight[lender_id], 1e-6)
                * rng.lognormal(mean=0.0, sigma=0.15)
                for lender_id in eligible
            ])
            proposed = remaining * scores / scores.sum()
            allocated_this_round = 0.0
            for lender_id, proposed_amount in zip(eligible, proposed):
                amount = min(float(proposed_amount), residual_capacity[lender_id])
                if amount <= 1e-12:
                    continue
                residual_capacity[lender_id] -= amount
                remaining -= amount
                allocated_this_round += amount
                haircut = 0.05 if channel == "repo" else 0.0
                exposure_rows.append({
                    "exposure_id": f"E{exposure_id:07d}","lender_id": lender_id,"borrower_id": borrower_id,"channel": channel,"exposure_amount": amount,"is_secured": int(channel == "repo"),"collateral_asset_id": "mixed_eligible_collateral_pool" if channel == "repo" else "unsecured","initial_haircut": haircut,"collateral_value": amount / max(1.0 - haircut, 1e-12) if channel == "repo" else 0.0,"initial_interest_rate": 0.02 if channel == "repo" else 0.025,
                })
                exposure_id += 1
            if allocated_this_round <= 1e-12:
                raise ValueError(f"Bilateral allocation stalled for {borrower_id} in {channel}.")

    exposures = pd.DataFrame(exposure_rows)
    exposures = exposures.groupby(
        ["lender_id","borrower_id","channel","is_secured","collateral_asset_id","initial_haircut","initial_interest_rate"],
        as_index=False,
    ).agg(exposure_amount=("exposure_amount", "sum"),collateral_value=("collateral_value", "sum"),)
    exposures.insert(0, "exposure_id", [f"E{index:07d}" for index in range(1, len(exposures) + 1)])
    lending_by_agent = exposures.pivot_table(index="lender_id",columns="channel",values="exposure_amount",aggfunc="sum",fill_value=0.0,)
    for index, agent in output_agents.iterrows():
        agent_id = agent["agent_id"]
        repo_lending = float(lending_by_agent.loc[agent_id, "repo"]) if agent_id in lending_by_agent.index and "repo" in lending_by_agent.columns else 0.0
        interbank_lending = float(lending_by_agent.loc[agent_id, "interbank"]) if agent_id in lending_by_agent.index and "interbank" in lending_by_agent.columns else 0.0
        total_lending = repo_lending + interbank_lending
        credit_reclassification = min(total_lending, float(output_agents.at[index, "value_credit_sensitive_asset"]))
        safe_reclassification = total_lending - credit_reclassification
        if safe_reclassification > float(output_agents.at[index, "value_safe_asset"]) + 1e-8:
            raise ValueError(f"Lending asset reclassification exceeds liquid holdings for {agent_id}.")
        output_agents.at[index, "value_credit_sensitive_asset"] -= credit_reclassification
        output_agents.at[index, "value_safe_asset"] -= safe_reclassification
        output_agents.at[index, "repo_lending_assets"] = repo_lending
        output_agents.at[index, "interbank_lending_assets"] = interbank_lending
        output_agents.at[index, "bilateral_lending_assets"] = total_lending
        # canonical names consumed by the exact bilateral-network builder.
        # initial claims are the utilised type-specific capacities.
        output_agents.at[index, "reverse_repo_assets"] = repo_lending
        output_agents.at[index, "interbank_loan_assets"] = interbank_lending
        output_agents.at[index, "repo_lending_capacity"] = repo_lending
        output_agents.at[index, "interbank_lending_capacity"] = interbank_lending
        row = output_agents.loc[index].to_dict()
        refresh_agent_asset_aggregates(row, asset_prices)
        for key, value in row.items():
            if key in output_agents.columns:
                output_agents.at[index, key] = value
    return output_agents, exposures


def build_agent_parameter_manifest() -> pd.DataFrame:

    rows = []

    for template in get_agent_templates():
        row = asdict(template)

        for asset_class in ASSET_CLASSES:
            row[f"template_weight_{asset_class}"] = template.portfolio_weights.get(asset_class, 0.0)

        row.pop("portfolio_weights", None)
        rows.append(row)

    manifest = pd.DataFrame(rows)
    manifest["agent_group_label"] = manifest.apply(
        lambda row: row["agent_group_label"] or get_agent_group_label(row["agent_group"]),
        axis=1,
    )
    manifest["mechanism_type"] = manifest.apply(
        lambda row: row["mechanism_type"] or row["agent_role"],
        axis=1,
    )

    manifest["methodological_role"] = manifest["agent_group"].map({
        "leveraged_financial_institution": "Core active balance-sheet agents exposed to funding, leverage, margin and haircut constraints.",
        "investment_fund": "Active portfolio agents with overlapping holdings and redemption or liquidity pressure.",
        "liquidity_provider": "Active market-absorption agents linked to market depth and price impact.",
        "funding_provider": "Reduced-form funding supply mechanism affecting roll-over and funding availability.",
        "policy_authority": "Reduced-form policy support mechanism for counterfactual liquidity or funding intervention.",
        "fundamental_investor": "Reduced-form stabilising demand mechanism active when liquidity and risk capacity allow.",
    })
    manifest["parameter_status"] = "assumed_baseline_requires_sensitivity_analysis"
    manifest["within_class_heterogeneity"] = "bounded_random_draws_with_fixed_seed"

    return manifest


def validate_agent_population(agents: pd.DataFrame,mechanisms: pd.DataFrame,exposures: pd.DataFrame,asset_prices: dict[str, float],) -> pd.DataFrame:
    """Enforce active-agent, reduced-form, accounting and network contracts."""

    checks = []
    def add(check: str, passed: bool, value: object, message: str) -> None:
        checks.append({"check": check,"status": "pass" if passed else "fail","value": value,"message": message,})

    for group in ACTIVE_AGENT_GROUPS:
        add(f"active_agent_group_{group}",agents["agent_group"].eq(group).any(),bool(agents["agent_group"].eq(group).any()),f"Active group {group} is represented.")
    for group in REDUCED_FORM_AGENT_GROUPS:
        add(f"reduced_form_group_{group}",mechanisms["agent_group"].eq(group).any(),bool(mechanisms["agent_group"].eq(group).any()),f"Reduced-form mechanism {group} is represented.")

    add("unique_agent_ids",not agents["agent_id"].duplicated().any(),int(agents["agent_id"].duplicated().sum()),"Active agent IDs are unique.")
    add("active_agents_only",agents["is_active_trading_agent"].eq(1).all(),int(agents["is_active_trading_agent"].ne(1).sum()),"The balance-sheet table contains active agents only.")
    reduced_exclusion = mechanisms[["participates_in_market_clearing","participates_in_default_engine","participates_in_bilateral_network"]].eq(0).all().all()
    add("reduced_form_excluded_from_engines",bool(reduced_exclusion),bool(reduced_exclusion),"Reduced-form mechanisms cannot enter trading, default or bilateral-network loops.")

    market_values = agents[[f"value_{asset_id}" for asset_id in ASSET_CLASSES]].sum(axis=1)
    asset_identity = agents["cash"] + market_values + agents["bilateral_lending_assets"]
    liability_identity = agents["liabilities"] + agents["equity"]
    funding_identity = agents["short_term_funding"] + agents["debt"] + agents["other_liabilities"]
    short_term_identity = agents["repo_borrowing"] + agents["interbank_borrowing"] + agents["wholesale_funding"]
    current_weights = agents[[f"weight_{asset_id}" for asset_id in ASSET_CLASSES]].sum(axis=1) + agents["weight_bilateral_lending_assets"]
    formula_checks = {
        "positive_total_assets": agents["total_assets"].gt(0).all(),
        "positive_equity": agents["equity"].gt(0).all(),
        "non_negative_balance_sheet_values": agents.select_dtypes(include=[np.number]).filter(regex="^(cash|value_|quantity_|liabilities|equity|repo_|interbank_|wholesale_|other_liabilities|bilateral_)").ge(-1e-10).all().all(),
        "asset_identity": np.allclose(asset_identity, agents["total_assets"], rtol=1e-9, atol=1e-8),
        "capital_identity": np.allclose(liability_identity, agents["total_assets"], rtol=1e-9, atol=1e-8),
        "liability_components": np.allclose(funding_identity, agents["liabilities"], rtol=1e-9, atol=1e-8),
        "short_term_funding_components": np.allclose(short_term_identity, agents["short_term_funding"], rtol=1e-9, atol=1e-8),
        "leverage_identity": np.allclose(agents["leverage"], agents["total_assets"] / agents["equity"], rtol=1e-9, atol=1e-8),
        "target_leverage_below_max": agents["target_leverage"].le(agents["max_leverage"]).all(),
        "belief_weights_sum_to_one": np.allclose(agents["public_signal_weight_lambda"] + agents["private_signal_weight"], 1.0, atol=1e-10),
        "current_asset_weights_sum_to_one": np.allclose(current_weights, 1.0, atol=1e-10),
    }
    for check_name, passed in formula_checks.items():
        add(check_name,bool(passed),bool(passed),check_name.replace("_", " ").capitalize())

    for asset_id, price in asset_prices.items():
        price_identity = np.allclose(agents[f"quantity_{asset_id}"] * price, agents[f"value_{asset_id}"], rtol=1e-9, atol=1e-8)
        add(f"quantity_price_identity_{asset_id}",bool(price_identity),bool(price_identity),f"Quantities and values agree for {asset_id}.")

    add("network_no_self_links",not exposures["lender_id"].eq(exposures["borrower_id"]).any(),int(exposures["lender_id"].eq(exposures["borrower_id"]).sum()),"The bilateral network has no self-links.")
    add("network_unique_exposure_ids",not exposures["exposure_id"].duplicated().any(),int(exposures["exposure_id"].duplicated().sum()),"Exposure IDs are unique.")
    active_ids = set(agents["agent_id"])
    unknown_network_ids = set(exposures["lender_id"]).union(exposures["borrower_id"]).difference(active_ids)
    add("network_contains_active_agents_only",not unknown_network_ids,sorted(unknown_network_ids),"Only active balance-sheet agents enter bilateral exposures.")
    borrower_channel = exposures.pivot_table(index="borrower_id",columns="channel",values="exposure_amount",aggfunc="sum",fill_value=0.0,)
    lender_channel = exposures.pivot_table(index="lender_id",columns="channel",values="exposure_amount",aggfunc="sum",fill_value=0.0,)
    for channel, liability_col, asset_col in [("repo", "repo_borrowing", "repo_lending_assets"),("interbank", "interbank_borrowing", "interbank_lending_assets")]:
        borrowed = agents.set_index("agent_id")[liability_col]
        allocated_borrowing = borrower_channel[channel].reindex(borrowed.index, fill_value=0.0) if channel in borrower_channel else pd.Series(0.0, index=borrowed.index)
        lent = agents.set_index("agent_id")[asset_col]
        allocated_lending = lender_channel[channel].reindex(lent.index, fill_value=0.0) if channel in lender_channel else pd.Series(0.0, index=lent.index)
        add(f"{channel}_borrower_totals_preserved",bool(np.allclose(borrowed, allocated_borrowing, rtol=1e-9, atol=1e-8)),float((borrowed - allocated_borrowing).abs().max()),f"Every borrower’s {channel} liability is allocated.")
        add(f"{channel}_lender_assets_preserved",bool(np.allclose(lent, allocated_lending, rtol=1e-9, atol=1e-8)),float((lent - allocated_lending).abs().max()),f"Every lender’s {channel} asset equals outgoing exposures.")
    add("lender_capacity_respected",agents["bilateral_lending_assets"].le(agents["bilateral_lending_capacity"] + 1e-8).all(),float((agents["bilateral_lending_assets"] - agents["bilateral_lending_capacity"]).max()),"No lender exceeds its initial bilateral capacity.")
    repo_collateral = exposures.loc[exposures["channel"].eq("repo")].groupby("borrower_id")["collateral_value"].sum()
    eligible_collateral = agents.set_index("agent_id")[[f"value_{asset_id}" for asset_id in ASSET_CLASSES if asset_id != "safe_asset"]].sum(axis=1)
    collateral_shortfall = (repo_collateral.reindex(eligible_collateral.index, fill_value=0.0) - eligible_collateral).clip(lower=0.0)
    add("repo_collateral_coverage",collateral_shortfall.le(1e-8).all(),float(collateral_shortfall.max()),"Initial repo borrowing is covered by the borrower’s eligible risky-asset pool.")

    heterogeneous_columns = ["target_leverage","risk_tolerance","liquidation_sensitivity","public_signal_weight_lambda"]
    for column in heterogeneous_columns:
        synchronised_classes = [name for name, group in agents.groupby("agent_class") if len(group) > 1 and group[column].nunique() <= 1]
        add(f"within_class_heterogeneity_{column}",not synchronised_classes,synchronised_classes,f"Within-class variation exists for {column}.")
    return pd.DataFrame(checks)


def build_agent_initialisation_summary(agents: pd.DataFrame,validation: pd.DataFrame,) -> pd.DataFrame:

    group_summary = (agents.groupby(["agent_group", "agent_class"], as_index=False).agg(agents=("agent_id", "count"),active_agents=("is_active_trading_agent", "sum"),total_assets=("total_assets", "sum"),total_equity=("equity", "sum"),mean_leverage=("leverage", "mean"),mean_funding_dependence=("funding_dependence", "mean"),mean_cash_buffer_target=("cash_buffer_target", "mean"),mean_liquidation_sensitivity=("liquidation_sensitivity", "mean"),))
    group_summary["validation_failures"] = validation["status"].eq("fail").sum()

    return group_summary


def initialise_agents(input_root: str | Path = DEFAULT_OUTPUT_ROOT,random_seed: int = 42,date_col: str = "Dates",start_date: str | None = None,end_date: str | None = None,) -> dict[str, pd.DataFrame]:

    input_root = Path(input_root).expanduser()
    master_state_panel = load_abm_master_state_panel(input_root=input_root, date_col=date_col,)

    if master_state_panel is None or master_state_panel.empty:
        raise FileNotFoundError(
            "A validated 40_abm_master_state_panel.csv is required. "
            "Unconditioned ABM initialisation is not permitted."
        )

    simulation_dates = pd.to_datetime(master_state_panel[date_col], errors="coerce")
    date_mask = simulation_dates.notna()
    if start_date is not None:
        date_mask &= simulation_dates >= pd.Timestamp(start_date)
    if end_date is not None:
        date_mask &= simulation_dates <= pd.Timestamp(end_date)
    master_state_panel = master_state_panel.loc[date_mask].copy()
    if master_state_panel.empty:
        raise ValueError(
            "No agent-initialisation state remains after applying the requested "
            f"date window ({start_date or 'start'} to {end_date or 'end'})."
        )

    initial_state = get_initial_simulation_state(master_state_panel=master_state_panel,date_col=date_col,)
    asset_prices = load_initial_asset_prices(input_root,initial_state["initial_date"],date_col=date_col,)

    agents = build_agent_population(random_seed=random_seed,asset_prices=asset_prices,initial_state=initial_state,)
    agents, exposures = build_bilateral_exposure_network(agents,asset_prices,random_seed=random_seed + 1,)
    mechanisms = build_reduced_form_mechanisms(initial_state)
    agents["initialisation_random_seed"] = random_seed
    exposures["initialisation_random_seed"] = random_seed + 1
    mechanisms["initialisation_random_seed"] = random_seed
    manifest = build_agent_parameter_manifest()
    validation = validate_agent_population(agents,mechanisms,exposures,asset_prices,)
    failures = validation.loc[validation["status"].eq("fail")]
    if not failures.empty:
        raise ValueError(
            "ABM agent initialisation failed validation:\n"
            + failures[["check", "message", "value"]].to_string(index=False)
        )
    summary = build_agent_initialisation_summary(agents=agents,validation=validation,)

    agents_path = input_root / INITIAL_AGENT_BALANCE_SHEETS_FILE.name
    mechanisms_path = input_root / REDUCED_FORM_MECHANISMS_FILE.name
    exposures_path = input_root / BILATERAL_EXPOSURE_NETWORK_FILE.name
    manifest_path = input_root / AGENT_PARAMETER_MANIFEST_FILE.name
    summary_path = input_root / AGENT_INITIALISATION_SUMMARY_FILE.name
    validation_path = input_root / AGENT_INITIALISATION_VALIDATION_FILE.name

    agents.to_csv(agents_path, index=False)
    mechanisms.to_csv(mechanisms_path, index=False)
    exposures.to_csv(exposures_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    summary.to_csv(summary_path, index=False)
    validation.to_csv(validation_path, index=False)

    print(f"Saved initial agent balance sheets: {agents_path}")
    print(f"Saved reduced-form mechanisms: {mechanisms_path}")
    print(f"Saved bilateral exposure network: {exposures_path}")
    print(f"Saved agent parameter manifest: {manifest_path}")
    print(f"Saved agent initialisation summary: {summary_path}")
    print(f"Saved agent initialisation validation: {validation_path}")
    print("\nAgent counts by group:")
    print(agents.groupby(["agent_group", "agent_class"]).size())
    print("\nAgent initialisation validation:")
    print(validation["status"].value_counts())

    return {"agents": agents,"reduced_form_mechanisms": mechanisms,"bilateral_exposures": exposures,"manifest": manifest,"summary": summary,"validation": validation,}


if __name__ == "__main__":
    initialise_agents(input_root=DEFAULT_OUTPUT_ROOT,random_seed=42,)
