"""Stable numerical indexes used by CUDA kernels.

The compiler additionally records an index for every numeric source column in
``metadata['feature_indexes']``.  These enums are the compact hot-path schema.
"""

from enum import IntEnum


class AgentFeature(IntEnum):
    CASH = 0
    POSTED_MARGIN = 1
    TOTAL_ASSETS = 2
    LONG_TERM_DEBT = 3
    REPO_BORROWING = 4
    INTERBANK_BORROWING = 5
    WHOLESALE_FUNDING = 6
    OTHER_LIABILITIES = 7
    LIABILITIES = 8
    EQUITY = 9
    LEVERAGE = 10
    MAX_LEVERAGE = 11
    BASE_MAX_LEVERAGE = 12
    FUNDING_DEPENDENCE = 13
    BASE_LIQUIDITY_BUFFER_TARGET = 14
    PUBLIC_SIGNAL_WEIGHT = 15
    PRIVATE_SIGNAL_WEIGHT = 16
    PRIVATE_STRESS_SIGNAL = 17
    PERCEIVED_CRISIS_PROBABILITY = 18
    CURRENT_FUNDING_COST_RATE = 19
    BASE_FUNDING_COST = 20
    CASH_REQUIRED = 21
    REQUIRED_MARGIN = 22
    MARGIN_CALL_DUE = 23
    UNPAID_MARGIN_CALL = 24
    BREACH_LEVERAGE = 25
    BREACH_CASH = 26
    BREACH_MARGIN = 27
    BREACH_TOTAL = 28
    DEFAULT_STATUS = 29
    ORDINARY_TRADING_ELIGIBLE = 30
    CUMULATIVE_FUNDING_COSTS = 31
    REVERSE_REPO_ASSETS = 32
    INTERBANK_LOAN_ASSETS = 33
    FUNDING_COST_MULTIPLIER = 34
    CASH_BUFFER_MULTIPLIER = 35
    FUNDING_SHORTFALL = 36
    UNPAID_FUNDING_COST = 37
    CREDIT_LOSS_RESERVE = 38


class AssetFeature(IntEnum):
    PRICE = 0
    INITIAL_PRICE = 1
    BASE_PRICE = 2
    MARKET_DEPTH = 3
    BASE_MARKET_DEPTH = 4
    MARGIN_REQUIREMENT = 5
    BASE_MARGIN_REQUIREMENT = 6
    COLLATERAL_HAIRCUT = 7
    PRICE_IMPACT_PARAMETER = 8
    OUTSTANDING_QUANTITY = 9
    EXTERNAL_INVENTORY = 10
    STABILISING_INVENTORY = 11
    EXTERNAL_CASH = 12
    REMAINING_STABILISING_CAPACITY = 13
    STRESS_SIGNAL = 14
    BUY_ORDER_QUANTITY = 15
    SELL_ORDER_QUANTITY = 16
    PRICE_RETURN = 17
    BASE_COLLATERAL_HAIRCUT = 18
    PENDING_DEFAULT_QUANTITY = 19
    STABILISING_BUY_QUANTITY = 20
    FUNDAMENTAL_PRICE = 21
    PREVIOUS_SHOCK_INDICATOR = 22
    STABILISING_SELL_QUANTITY = 23
    INITIAL_STABILISING_CAPACITY = 24
    CAPACITY_REPLENISHMENT = 25


class ExposureFeature(IntEnum):
    VALUE = 0
    INITIAL_VALUE = 1
    RECOVERY_RATE = 2
    LOSS_GIVEN_DEFAULT = 3
    COLLATERAL_QUANTITY = 4
    COLLATERAL_VALUE = 5
    BASE_ROLLOVER_PROBABILITY = 6
    ROLLOVER_SENSITIVITY = 7
    IS_ACTIVE = 8
    TICKS_TO_MATURITY = 9
    CUMULATIVE_DEFAULT_LOSS = 10
    CUMULATIVE_FUNDING_WITHDRAWAL = 11
    HAIRCUT = 12
    MATURITY_INTERVAL_TICKS = 13


class ConstraintFeature(IntEnum):
    FUNDING_COST_MULTIPLIER = 0
    COLLATERAL_HAIRCUT_MULTIPLIER = 1
    LEVERAGE_LIMIT_MULTIPLIER = 2
    MARGIN_REQUIREMENT_MULTIPLIER = 3
    MARKET_DEPTH_MULTIPLIER = 4
    CASH_BUFFER_MULTIPLIER = 5
    PUBLIC_CRISIS_PROBABILITY = 6


AGENT_SOURCE_COLUMNS = {
    AgentFeature.CASH: "cash",
    AgentFeature.POSTED_MARGIN: "posted_margin_cash",
    AgentFeature.TOTAL_ASSETS: "total_assets",
    AgentFeature.LONG_TERM_DEBT: "long_term_debt",
    AgentFeature.REPO_BORROWING: "repo_borrowing",
    AgentFeature.INTERBANK_BORROWING: "interbank_borrowing",
    AgentFeature.WHOLESALE_FUNDING: "wholesale_funding",
    AgentFeature.OTHER_LIABILITIES: "other_liabilities",
    AgentFeature.LIABILITIES: "liabilities",
    AgentFeature.EQUITY: "equity",
    AgentFeature.LEVERAGE: "leverage",
    AgentFeature.MAX_LEVERAGE: "max_leverage",
    AgentFeature.BASE_MAX_LEVERAGE: "base_max_leverage",
    AgentFeature.FUNDING_DEPENDENCE: "funding_dependence",
    AgentFeature.BASE_LIQUIDITY_BUFFER_TARGET: "base_liquidity_buffer_target",
    AgentFeature.PUBLIC_SIGNAL_WEIGHT: "public_signal_weight",
    AgentFeature.PRIVATE_SIGNAL_WEIGHT: "private_signal_weight",
    AgentFeature.PRIVATE_STRESS_SIGNAL: "private_stress_signal",
    AgentFeature.PERCEIVED_CRISIS_PROBABILITY: "perceived_crisis_probability",
    AgentFeature.CURRENT_FUNDING_COST_RATE: "current_funding_cost_rate",
    AgentFeature.BASE_FUNDING_COST: "base_funding_cost",
    AgentFeature.DEFAULT_STATUS: "default_status",
    AgentFeature.ORDINARY_TRADING_ELIGIBLE: "ordinary_trading_eligible",
    AgentFeature.REVERSE_REPO_ASSETS: "reverse_repo_assets",
    AgentFeature.INTERBANK_LOAN_ASSETS: "interbank_loan_assets",
    AgentFeature.REQUIRED_MARGIN: "required_margin_balance",
    AgentFeature.MARGIN_CALL_DUE: "margin_call_due",
    AgentFeature.UNPAID_MARGIN_CALL: "unpaid_margin_call",
    AgentFeature.CASH_REQUIRED: "cash_required",
    AgentFeature.CUMULATIVE_FUNDING_COSTS: "cumulative_funding_costs",
    AgentFeature.FUNDING_COST_MULTIPLIER: "funding_cost_multiplier",
    AgentFeature.CASH_BUFFER_MULTIPLIER: "cash_buffer_multiplier",
    AgentFeature.FUNDING_SHORTFALL: "funding_shortfall_i_t",
    AgentFeature.UNPAID_FUNDING_COST: "unpaid_funding_cost_i_t",
    AgentFeature.CREDIT_LOSS_RESERVE: "credit_loss_reserve",
}

ASSET_SOURCE_COLUMNS = {
    AssetFeature.PRICE: "price", AssetFeature.INITIAL_PRICE: "initial_price",
    AssetFeature.BASE_PRICE: "base_price", AssetFeature.MARKET_DEPTH: "Depth_j_t",
    AssetFeature.BASE_MARKET_DEPTH: "base_market_depth",
    AssetFeature.MARGIN_REQUIREMENT: "m_j_t",
    AssetFeature.BASE_MARGIN_REQUIREMENT: "base_margin_requirement",
    AssetFeature.COLLATERAL_HAIRCUT: "h_j_t",
    AssetFeature.PRICE_IMPACT_PARAMETER: "lambda_j_t",
    AssetFeature.OUTSTANDING_QUANTITY: "q_outstanding_j_t",
    AssetFeature.STRESS_SIGNAL: "S_k_t",
    AssetFeature.BUY_ORDER_QUANTITY: "buy_order_quantity",
    AssetFeature.SELL_ORDER_QUANTITY: "sell_order_quantity",
    AssetFeature.PRICE_RETURN: "price_return",
    AssetFeature.EXTERNAL_INVENTORY: "external_market_inventory_quantity",
    AssetFeature.STABILISING_INVENTORY: "stabilising_inventory_quantity",
    AssetFeature.EXTERNAL_CASH: "external_market_cash",
    AssetFeature.REMAINING_STABILISING_CAPACITY: "remaining_stabilising_capacity_value",
    AssetFeature.BASE_COLLATERAL_HAIRCUT: "base_collateral_haircut",
    AssetFeature.PENDING_DEFAULT_QUANTITY: "pending_default_price_impact_quantity",
    AssetFeature.FUNDAMENTAL_PRICE: "fundamental_price",
    AssetFeature.PREVIOUS_SHOCK_INDICATOR: "previous_shock_indicator",
    AssetFeature.STABILISING_SELL_QUANTITY: "stabilising_sell_order_quantity",
    AssetFeature.INITIAL_STABILISING_CAPACITY: "initial_stabilising_capacity_value",
    AssetFeature.CAPACITY_REPLENISHMENT: "stabilising_capacity_replenishment_value",
}

EXPOSURE_SOURCE_COLUMNS = {
    ExposureFeature.VALUE: "exposure_value",
    ExposureFeature.INITIAL_VALUE: "initial_exposure_value",
    ExposureFeature.RECOVERY_RATE: "recovery_rate",
    ExposureFeature.LOSS_GIVEN_DEFAULT: "loss_given_default",
    ExposureFeature.COLLATERAL_QUANTITY: "collateral_quantity",
    ExposureFeature.COLLATERAL_VALUE: "collateral_value",
    ExposureFeature.BASE_ROLLOVER_PROBABILITY: "base_rollover_probability",
    ExposureFeature.ROLLOVER_SENSITIVITY: "rollover_sensitivity_to_crisis",
    ExposureFeature.IS_ACTIVE: "is_active",
    ExposureFeature.TICKS_TO_MATURITY: "ticks_to_maturity",
    ExposureFeature.CUMULATIVE_DEFAULT_LOSS: "cumulative_default_loss",
    ExposureFeature.CUMULATIVE_FUNDING_WITHDRAWAL: "cumulative_funding_withdrawal",
    ExposureFeature.HAIRCUT: "haircut",
    ExposureFeature.MATURITY_INTERVAL_TICKS: "maturity_interval_ticks",
}

CONSTRAINT_COLUMNS = [
    "target_funding_cost_multiplier", "target_collateral_haircut_multiplier",
    "target_leverage_limit_multiplier", "target_margin_requirement_multiplier",
    "target_market_depth_multiplier", "target_cash_buffer_requirement_multiplier",
    "public_crisis_probability",
]
