"""Vectorised float64 state transitions used by the CUDA runner."""

from __future__ import annotations
import torch

from .schema import AgentFeature as A, AssetFeature as J, ExposureFeature as E
from .state import CUDAState

EPS = 1e-12


def recompute_balance_sheets(state: CUDAState) -> CUDAState:
    values = state.holdings * state.asset[:, None, :, J.PRICE]
    claims = state.agent[..., A.REVERSE_REPO_ASSETS] + state.agent[..., A.INTERBANK_LOAN_ASSETS]
    total = (
        state.agent[..., A.CASH]
        + state.agent[..., A.POSTED_MARGIN]
        + values.sum(-1)
        + claims
        - state.agent[..., A.CREDIT_LOSS_RESERVE].clamp_min(0.0)
    ).clamp_min(0.0)
    liabilities = sum(state.agent[..., i] for i in (
        A.LONG_TERM_DEBT, A.REPO_BORROWING, A.INTERBANK_BORROWING,
        A.WHOLESALE_FUNDING, A.OTHER_LIABILITIES,
    ))
    equity = total - liabilities
    leverage = torch.where(equity.abs() > EPS, total / equity, torch.full_like(total, 999.0))
    state.agent[..., A.TOTAL_ASSETS] = total
    state.agent[..., A.LIABILITIES] = liabilities
    state.agent[..., A.EQUITY] = equity
    state.agent[..., A.LEVERAGE] = torch.nan_to_num(leverage, nan=999.0, posinf=999.0, neginf=999.0)
    return state


def update_beliefs(state: CUDAState, public_crisis_probability: torch.Tensor) -> CUDAState:
    total = state.agent[..., A.TOTAL_ASSETS].clamp_min(EPS)
    lev_pressure = (state.agent[..., A.LEVERAGE] / state.agent[..., A.MAX_LEVERAGE].clamp_min(EPS)).clamp(0, 2) / 2
    target = state.agent[..., A.BASE_LIQUIDITY_BUFFER_TARGET].clamp_min(EPS)
    liquidity = ((target - state.agent[..., A.CASH] / total).clamp_min(0) / target).clamp(0, 1)
    stressed_exposure = ((state.holdings * state.asset[:, None, :, J.PRICE]) / total[..., None] * (state.asset[:, None, :, J.STRESS_SIGNAL].clamp_min(0) / 4).clamp_max(1)).sum(-1).clamp(0, 1)
    public = public_crisis_probability.reshape(-1, 1)
    private = (0.35 * lev_pressure + 0.25 * liquidity + 0.20 * state.agent[..., A.FUNDING_DEPENDENCE].clamp(0, 1) * public + 0.20 * stressed_exposure).clamp(0, 1)
    pw = state.agent[..., A.PUBLIC_SIGNAL_WEIGHT].clamp(0, 1)
    iw = state.agent[..., A.PRIVATE_SIGNAL_WEIGHT].clamp(0, 1)
    denom = (pw + iw).clamp_min(EPS)
    state.agent[..., A.PRIVATE_STRESS_SIGNAL] = private
    state.agent[..., A.PERCEIVED_CRISIS_PROBABILITY] = ((pw * public + iw * private) / denom).clamp(0, 1)
    return state


def update_constraints(
    state: CUDAState,
    condition: torch.Tensor,
    *,
    agent_targets: torch.Tensor | None = None,
    asset_targets: torch.Tensor | None = None,
    safe_asset_mask: torch.Tensor | None = None,
    recovery: torch.Tensor | None = None,
    target_leverage_adjustment_speed: torch.Tensor | float = 1.0,
    liquidity_hoarding_pressure: torch.Tensor | None = None,
    initialise: bool = False,
    policy_expansion_intensity: torch.Tensor | float = 0.0,
    policy_support_level: torch.Tensor | float = 0.0,
) -> CUDAState:
    funding, _, leverage, margin, depth, cash, crisis = condition.unbind(-1)
    funding, leverage, cash, crisis = funding[:, None], leverage[:, None], cash[:, None], crisis[:, None]
    if agent_targets is not None:
        funding = agent_targets[..., 0]
        leverage = agent_targets[..., 2]
        cash = agent_targets[..., 4]
    target_lev = (state.agent[..., A.BASE_MAX_LEVERAGE] * leverage).clamp_min(1.0)
    if initialise:
        state.agent[..., A.MAX_LEVERAGE] = target_lev
        effective_funding, effective_cash = funding, cash
    else:
        old = state.agent[..., A.MAX_LEVERAGE]
        easing = torch.where((recovery if recovery is not None else torch.zeros(state.batch_size, dtype=torch.bool, device=old.device))[:, None], 0.04, 0.08)
        leverage_speed_scale = torch.as_tensor(
            target_leverage_adjustment_speed, dtype=state.agent.dtype, device=state.agent.device
        ).clamp(0.0, 3.0)
        if leverage_speed_scale.ndim == 0:
            leverage_speed_scale = leverage_speed_scale.expand(state.batch_size)
        lev_speed = torch.where(target_lev < old, 0.35, easing)
        lev_speed = (lev_speed * leverage_speed_scale[:, None]).clamp_max(1.0)
        state.agent[..., A.MAX_LEVERAGE] = old + lev_speed * (target_lev - old)
        old_funding = state.agent[..., A.FUNDING_COST_MULTIPLIER]
        old_cash = state.agent[..., A.CASH_BUFFER_MULTIPLIER]
        effective_funding = old_funding + torch.where(funding > old_funding, 0.35, easing) * (funding - old_funding)
        effective_cash = old_cash + torch.where(cash > old_cash, 0.35, easing) * (cash - old_cash)
    state.agent[..., A.FUNDING_COST_MULTIPLIER] = effective_funding
    state.agent[..., A.CASH_BUFFER_MULTIPLIER] = effective_cash
    perceived = state.agent[..., A.PERCEIVED_CRISIS_PROBABILITY]
    boost = 0.75 * state.liquidity_strategy[None] + 0.35 * state.conservative_strategy[None]
    empirical_hoarding = (
        torch.zeros_like(perceived)
        if liquidity_hoarding_pressure is None
        else liquidity_hoarding_pressure.clamp(0.0, 1.0)
    )
    heterogeneous_hoarding_weight = (
        0.50
        + 0.50 * state.liquidity_strategy[None]
        + 0.25 * state.conservative_strategy[None]
    ).clamp(0.50, 1.25)
    empirical_cash_modifier = (
        1.0 + 0.75 * empirical_hoarding * heterogeneous_hoarding_weight
    ).clamp(1.0, 1.75)
    cash_required = (
        state.agent[..., A.TOTAL_ASSETS]
        * state.agent[..., A.BASE_LIQUIDITY_BUFFER_TARGET]
        * effective_cash
        * (1 + boost * perceived)
        * empirical_cash_modifier
    ).clamp_min(0)
    state.agent[..., A.CASH_REQUIRED] = torch.minimum(cash_required, state.agent[..., A.TOTAL_ASSETS].clamp_min(0))
    # policy-driven rate suppression: real central-bank accommodation (e.g.
    # covid-era rate pins and unlimited-liquidity operations) keeps funding
    # rates flat even while the model's own crisis signal is elevated -- a
    # channel the funding-cost mechanism otherwise has no way to represent.
    # at policy_expansion_intensity == 0 (the baseline default) this is a
    # complete no-op. driven by policy_support_level (an attack-fast,
    # release-slow envelope), not raw per-tick crisis probability, so
    # suppression persists into early recovery and fades gradually rather
    # than switching off the instant crisis probability itself declines.
    policy_intensity = (
        policy_expansion_intensity
        if torch.is_tensor(policy_expansion_intensity)
        else torch.as_tensor(policy_expansion_intensity, dtype=state.agent.dtype, device=state.agent.device)
    )
    if policy_intensity.dim() == 1:
        policy_intensity = policy_intensity[:, None]
    support_level = (
        policy_support_level
        if torch.is_tensor(policy_support_level)
        else torch.as_tensor(policy_support_level, dtype=state.agent.dtype, device=state.agent.device)
    )
    if support_level.dim() == 1:
        support_level = support_level[:, None]
    funding_rate_suppression = (1.0 - policy_intensity * support_level).clamp(0.2, 1.0)
    state.agent[..., A.CURRENT_FUNDING_COST_RATE] = (
        state.agent[..., A.BASE_FUNDING_COST] * effective_funding * funding_rate_suppression
    )
    depth_target, haircut_target, margin_target = depth[:, None], condition[:, 1, None], margin[:, None]
    if asset_targets is not None:
        depth_target, haircut_target, margin_target = asset_targets[..., 0], asset_targets[..., 1], asset_targets[..., 2]
    safe = (safe_asset_mask if safe_asset_mask is not None else torch.zeros(state.asset.shape[1], dtype=torch.bool, device=state.asset.device))[None]
    lower = torch.where(safe, 0.5, 1.0)
    depth_target = depth_target.clamp(0.10, 1.0)
    haircut_target = torch.maximum(haircut_target.clamp(max=4.0), lower)
    margin_target = torch.maximum(margin_target.clamp(max=4.0), lower)
    old_depth = (state.asset[..., J.MARKET_DEPTH] / state.asset[..., J.BASE_MARKET_DEPTH].clamp_min(EPS)).clamp(0.10, 1.0)
    old_haircut = torch.maximum(state.asset[..., J.COLLATERAL_HAIRCUT] / state.asset[..., J.BASE_COLLATERAL_HAIRCUT].clamp_min(EPS), lower)
    old_margin = torch.maximum(state.asset[..., J.MARGIN_REQUIREMENT] / state.asset[..., J.BASE_MARGIN_REQUIREMENT].clamp_min(EPS), lower)
    if initialise:
        effective_depth, effective_haircut, effective_margin = depth_target, haircut_target, margin_target
    else:
        easing_asset = torch.where((recovery if recovery is not None else torch.zeros(state.batch_size, dtype=torch.bool, device=state.asset.device))[:, None], 0.04, 0.08)
        effective_depth = old_depth + torch.where(depth_target < old_depth, 0.35, easing_asset) * (depth_target - old_depth)
        effective_haircut = old_haircut + torch.where(haircut_target > old_haircut, 0.35, easing_asset) * (haircut_target - old_haircut)
        effective_margin = old_margin + torch.where(margin_target > old_margin, 0.35, easing_asset) * (margin_target - old_margin)
    state.asset[..., J.MARKET_DEPTH] = state.asset[..., J.BASE_MARKET_DEPTH] * effective_depth.clamp(0.10, 1.0)
    state.asset[..., J.MARGIN_REQUIREMENT] = (state.asset[..., J.BASE_MARGIN_REQUIREMENT] * effective_margin).clamp(0, 0.95)
    state.asset[..., J.COLLATERAL_HAIRCUT] = (state.asset[..., J.BASE_COLLATERAL_HAIRCUT] * effective_haircut).clamp(0, 0.95)
    if asset_targets is not None:
        state.asset[..., J.PRICE_IMPACT_PARAMETER] = asset_targets[..., 3].clamp_min(0)
    return state


def apply_funding_costs(state: CUDAState, periods_per_year: int = 252) -> CUDAState:
    funding = sum(state.agent[..., i] for i in (A.REPO_BORROWING, A.INTERBANK_BORROWING, A.WHOLESALE_FUNDING))
    # the initial balance sheet is a going concern: ordinary asset income
    # offsets its baseline funding carry. the stress loss is therefore the
    # excess spread above the base rate, not the entire coupon. charging the
    # gross rate without modelling asset income made every calm year
    # mechanically loss-making and generated pre-gfc insolvencies.
    excess_rate = (
        state.agent[..., A.CURRENT_FUNDING_COST_RATE]
        - state.agent[..., A.BASE_FUNDING_COST]
    ).clamp_min(0.0)
    cost = funding * excess_rate / periods_per_year
    eligible = (state.agent[..., A.DEFAULT_STATUS] < 1) & (state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1)
    cost = torch.where(eligible, cost, 0.0)
    paid = torch.minimum(cost, state.agent[..., A.CASH].clamp_min(0))
    state.agent[..., A.CASH] -= paid
    state.agent[..., A.OTHER_LIABILITIES] += (cost - paid).clamp_min(0)
    state.agent[..., A.UNPAID_FUNDING_COST] = (cost - paid).clamp_min(0)
    state.agent[..., A.CUMULATIVE_FUNDING_COSTS] += cost
    return state


def apply_credit_loss_write_downs(
    state: CUDAState,
    crisis: torch.Tensor,
    intensity: torch.Tensor | float,
    maximum_reserve: torch.Tensor | None = None,
    minimum_remaining_equity: torch.Tensor | None = None,
) -> CUDAState:
    """Recognise crisis credit impairment as a bounded contra-asset reserve.

    ``minimum_remaining_equity`` limits the *newly recognised* provision to
    loss-absorbing capital available after the day's market marking.  Losses
    beyond that amount remain unrecognised rather than using a bookkeeping
    reserve to make an otherwise solvent agent mechanically insolvent.  True
    insolvency from market, funding or counterparty losses remains handled by
    the ordinary default kernel.
    """
    rate = torch.as_tensor(
        intensity, dtype=state.agent.dtype, device=state.agent.device
    ).clamp(0.0, 0.004)
    if rate.ndim == 0:
        rate = rate.expand(state.batch_size)
    marked_holdings = (
        state.holdings * state.asset[:, None, :, J.PRICE]
    ).sum(-1).clamp_min(0.0)
    bilateral_claims = (
        state.agent[..., A.REVERSE_REPO_ASSETS]
        + state.agent[..., A.INTERBANK_LOAN_ASSETS]
    ).clamp_min(0.0)
    gross_credit_exposure = marked_holdings + bilateral_claims
    existing = state.agent[..., A.CREDIT_LOSS_RESERVE].clamp_min(0.0)
    increment = (
        gross_credit_exposure
        * rate[:, None]
        * crisis[:, None].clamp(0.0, 1.0)
    )
    reserve_cap = 0.35 * gross_credit_exposure
    if maximum_reserve is not None:
        # credit impairment is an independent equity-loss channel, not an
        # automatic insolvency switch.  bound it by initial loss-absorbing
        # capital so cma-es can reproduce large aggregate equity depletion
        # without mechanically cancelling every secured-funding relationship.
        reserve_cap = torch.minimum(
            reserve_cap,
            maximum_reserve.to(
                dtype=state.agent.dtype, device=state.agent.device
            ).clamp_min(0.0),
        )
    if minimum_remaining_equity is not None:
        equity_floor = minimum_remaining_equity.to(
            dtype=state.agent.dtype, device=state.agent.device
        ).clamp_min(0.0)
        # current equity already reflects ``existing`` reserve.  consequently
        # the largest admissible total reserve is the existing balance plus
        # equity available above the prudential floor.
        capital_available_cap = (
            existing
            + (
                state.agent[..., A.EQUITY] - equity_floor
            ).clamp_min(0.0)
        )
        reserve_cap = torch.minimum(reserve_cap, capital_available_cap)
    capped_reserve = torch.minimum(
        existing + increment,
        reserve_cap,
    )
    state.agent[..., A.CREDIT_LOSS_RESERVE] = torch.maximum(existing, capped_reserve)
    return state


def apply_repo_collateral_haircuts(
    state: CUDAState,
    haircut_sensitivity: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Mark repo collateral to market, request top-ups, and return edge coverage."""
    coverage = torch.ones(
        (state.batch_size, state.exposure.shape[1]),
        dtype=state.agent.dtype,
        device=state.agent.device,
    )
    repo_edge_tensor = torch.where(state.exposure_type_index.eq(0))[0]
    if repo_edge_tensor.numel() == 0:
        return coverage
    borrowers = state.borrower_index[repo_edge_tensor]
    assets = state.collateral_asset_index[repo_edge_tensor]
    price = state.asset[:, assets, J.PRICE].clamp_min(EPS)
    sensitivity = torch.as_tensor(
        haircut_sensitivity, dtype=state.agent.dtype, device=state.agent.device
    )
    if sensitivity.ndim == 0:
        sensitivity = sensitivity.expand(state.batch_size)
    # the empirical stress-mapping stage supplies an exogenous, data-driven
    # haircut level. 2008's repo contraction was driven as much by rising
    # haircuts on structured-credit collateral as by counterparty rollover
    # aversion (rollover_funding's separate, already-calibrated channel).
    # this calibrated multiplier lets cma-es scale how hard that empirical
    # haircut signal actually bites, independent of rollover sensitivity.
    haircut = (
        state.asset[:, assets, J.COLLATERAL_HAIRCUT] * sensitivity[:, None]
    ).clamp(0.0, 0.95)
    value = state.exposure[:, repo_edge_tensor, E.VALUE].clamp_min(0.0)
    collateral_quantity = state.exposure[
        :, repo_edge_tensor, E.COLLATERAL_QUANTITY
    ].clamp_min(0.0)
    collateral_value = collateral_quantity * price
    required_value = value / (1.0 - haircut).clamp_min(0.05)
    requested_top_up = (
        (required_value - collateral_value).clamp_min(0.0) / price
    )

    # preserve the former edge-order collateral allocation exactly without
    # launching a separate cuda kernel sequence for every repo facility.  for
    # each borrower/asset group, an edge receives only the collateral left
    # after all earlier edges' requests.  the dense mask is tiny (the compiled
    # gfc network has only a few hundred repo edges) and turns hundreds of
    # serial launches per tick into one batched matrix multiplication.
    asset_count = state.holdings.shape[2]
    group = borrowers * asset_count + assets
    edge_position = torch.arange(
        repo_edge_tensor.numel(), device=state.agent.device
    )
    earlier_same_group = (
        group[:, None].eq(group[None, :])
        & edge_position[:, None].gt(edge_position[None, :])
    )
    prior_requested = requested_top_up @ earlier_same_group.to(
        requested_top_up.dtype
    ).T
    free_collateral = (
        state.holdings[:, borrowers, assets]
        - state.encumbered[:, borrowers, assets]
    ).clamp_min(0.0)
    top_up_quantity = torch.minimum(
        requested_top_up,
        (free_collateral - prior_requested).clamp_min(0.0),
    )
    collateral_quantity = collateral_quantity + top_up_quantity
    collateral_value = collateral_quantity * price
    state.exposure[:, repo_edge_tensor, E.COLLATERAL_QUANTITY] = (
        collateral_quantity
    )
    state.exposure[:, repo_edge_tensor, E.COLLATERAL_VALUE] = collateral_value
    state.exposure[:, repo_edge_tensor, E.HAIRCUT] = haircut
    state.encumbered.flatten(1).scatter_add_(
        1,
        group[None].expand(state.batch_size, -1),
        top_up_quantity,
    )
    secured_value = collateral_value * (1.0 - haircut)
    edge_coverage = torch.where(
        value > EPS,
        (secured_value / value.clamp_min(EPS)).clamp(0.0, 1.0),
        1.0,
    )
    coverage[:, repo_edge_tensor] = edge_coverage
    state.agent[..., A.FUNDING_SHORTFALL].scatter_add_(
        1,
        borrowers[None].expand(state.batch_size, -1),
        (value - secured_value).clamp_min(0.0),
    )
    return coverage


def compute_margin_calls(state: CUDAState, *, initialise: bool = False) -> CUDAState:
    required = (state.holdings * state.asset[:, None, :, J.PRICE] * state.asset[:, None, :, J.MARGIN_REQUIREMENT]).sum(-1)
    required = torch.where(state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1, required, 0.0)
    posted = state.agent[..., A.POSTED_MARGIN].clamp_min(0)
    release = (posted - required).clamp_min(0)
    cash = state.agent[..., A.CASH].clamp_min(0) + release
    posted -= release
    due = (required - posted).clamp_min(0)
    if initialise:
        paid = torch.minimum(due, cash)
        cash = cash - paid
        posted = posted + paid
        due = (required - posted).clamp_min(0)
    state.agent[..., A.CASH] = cash
    state.agent[..., A.POSTED_MARGIN] = posted
    state.agent[..., A.REQUIRED_MARGIN] = required
    state.agent[..., A.MARGIN_CALL_DUE] = due
    state.agent[..., A.UNPAID_MARGIN_CALL] = due
    return state


def settle_margin_calls(state: CUDAState) -> CUDAState:
    due = state.agent[..., A.MARGIN_CALL_DUE].clamp_min(0)
    cash = state.agent[..., A.CASH].clamp_min(0)
    eligible = (state.agent[..., A.DEFAULT_STATUS] == 0) & (state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1)
    paid = torch.where(eligible, torch.minimum(due, cash), 0.0)
    state.agent[..., A.CASH] = cash - paid
    state.agent[..., A.POSTED_MARGIN] += paid
    state.agent[..., A.UNPAID_MARGIN_CALL] = (due - paid).clamp_min(0)
    return state


def compute_and_settle_margin(state: CUDAState) -> CUDAState:
    compute_margin_calls(state)
    return settle_margin_calls(state)


def detect_constraint_breaches(state: CUDAState) -> CUDAState:
    total = state.agent[..., A.TOTAL_ASSETS].clamp_min(1.0)
    max_lev = state.agent[..., A.MAX_LEVERAGE].clamp_min(EPS)
    lev = ((state.agent[..., A.LEVERAGE] - max_lev).clamp_min(0) / max_lev).clamp_max(5)
    cash = ((state.agent[..., A.CASH_REQUIRED] - state.agent[..., A.CASH]).clamp_min(0) / total).clamp_max(5)
    margin = (state.agent[..., A.UNPAID_MARGIN_CALL] / total).clamp(0, 5)
    eligible = state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1
    state.agent[..., A.BREACH_LEVERAGE] = torch.where(eligible, lev, 0.0)
    state.agent[..., A.BREACH_CASH] = torch.where(eligible, cash, 0.0)
    state.agent[..., A.BREACH_MARGIN] = torch.where(eligible, margin, 0.0)
    state.agent[..., A.BREACH_TOTAL] = torch.where(eligible, (lev + cash + margin).clamp_max(10), 0.0)
    return state


def generate_orders(
    state: CUDAState,
    safe_asset_mask: torch.Tensor,
    recovery_indicator: torch.Tensor | None = None,
    reentry_sensitivity: torch.Tensor | float = 0.15,
    forced_liquidation_intensity: torch.Tensor | float = 1.0,
    asset_forced_sale_pressure: torch.Tensor | None = None,
    deleveraging_execution_speed: torch.Tensor | float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU-equivalent fixed-shape sell, buy and forced-sale orders."""
    free = (state.holdings - state.encumbered).clamp_min(0)
    eligible = (state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1) & (state.agent[..., A.DEFAULT_STATUS] == 0)
    total = state.agent[..., A.TOTAL_ASSETS].clamp_min(EPS)
    equity = state.agent[..., A.EQUITY]
    liabilities = state.agent[..., A.LIABILITIES].clamp_min(0)
    cash = state.agent[..., A.CASH].clamp_min(0)
    cash_buffer = state.agent[..., A.CASH_REQUIRED].clamp_min(0)
    margin_due = state.agent[..., A.MARGIN_CALL_DUE].clamp_min(0)
    perceived = state.agent[..., A.PERCEIVED_CRISIS_PROBABILITY].clamp(0, 1)
    max_leverage = state.agent[..., A.MAX_LEVERAGE].clamp_min(1)
    repayment = torch.minimum((total - max_leverage * equity.clamp_min(0)).clamp_min(0), liabilities)
    liquidity_shortfall = (cash_buffer + margin_due - cash).clamp_min(0)
    liquidation_scale = torch.as_tensor(
        forced_liquidation_intensity, dtype=state.agent.dtype, device=state.agent.device
    ).clamp(0.0, 3.0)
    if liquidation_scale.ndim == 0:
        liquidation_scale = liquidation_scale.expand(state.batch_size)
    liquidity_speed = (
        state.liquidation_sensitivity[None]
        * liquidation_scale[:, None]
        * (1 + 0.25 * perceived)
    ).clamp(0.0, 0.75)
    deleveraging_speed = torch.as_tensor(
        deleveraging_execution_speed,
        dtype=state.agent.dtype,
        device=state.agent.device,
    ).clamp(0.0, 0.35)
    if deleveraging_speed.ndim == 0:
        deleveraging_speed = deleveraging_speed.expand(state.batch_size)
    repayment_execution = repayment * deleveraging_speed[:, None]
    remaining = repayment_execution + liquidity_shortfall * liquidity_speed
    forced = torch.zeros_like(free)
    free_after = free.clone()
    if asset_forced_sale_pressure is None:
        liquidation_order = state.priority_order[None].expand(
            state.batch_size, -1, -1
        )
    else:
        # preserve each strategy's ordinary priority, but allow a high
        # empirical pressure score to advance an asset by at most roughly
        # one-and-a-half positions. this changes composition, not total need.
        base_rank = torch.empty_like(
            state.priority_order, dtype=state.agent.dtype
        )
        rank_values = torch.arange(
            state.holdings.shape[2],
            dtype=state.agent.dtype,
            device=state.agent.device,
        )[None].expand(state.holdings.shape[1], -1)
        base_rank.scatter_(1, state.priority_order, rank_values)
        pressure = asset_forced_sale_pressure.clamp(0.0, 1.0)
        adjusted_rank = base_rank[None] - 1.5 * pressure[:, None, :]
        liquidation_order = adjusted_rank.argsort(dim=2, stable=True)
    for rank in range(state.holdings.shape[2]):
        indexes = liquidation_order[:, :, rank]
        price = state.asset[..., J.PRICE][:, None, :].expand(-1, state.holdings.shape[1], -1).gather(2, indexes[..., None]).squeeze(-1).clamp_min(EPS)
        available = free_after.gather(2, indexes[..., None]).squeeze(-1)
        quantity = torch.minimum(available, remaining / price)
        forced.scatter_(2, indexes[..., None], quantity[..., None])
        free_after.scatter_(2, indexes[..., None], (available - quantity)[..., None])
        remaining = (remaining - quantity * price).clamp_min(0)
    target = state.target_weights[None].expand(state.batch_size, -1, -1).clone()
    risky_scale = 0.20 + 0.80 * state.risk_tolerance[None] * (1 - perceived)
    target *= risky_scale[..., None]
    safe_adjustment = 1 + perceived * (1 - state.risk_tolerance[None])
    target = torch.where(safe_asset_mask[None, None], state.target_weights[None] * safe_adjustment[..., None], target)
    target /= target.sum(-1, keepdim=True).clamp_min(EPS)
    values = state.holdings * state.asset[:, None, :, J.PRICE]
    investable = values.sum(-1) + (cash - cash_buffer - margin_due).clamp_min(0)
    # calm-period portfolio adjustment must be gradual. a fixed 3% minimum
    # caused large initial reallocations to hit daily price-return caps before
    # the observed crisis began.
    base_decision_speed = (
        0.002
        + 0.08
        * perceived
        * (perceived - state.risk_tolerance[None]).abs()
    ).clamp(0.002, 0.15)
    recovery = (
        torch.zeros(state.batch_size, dtype=state.agent.dtype, device=state.agent.device)
        if recovery_indicator is None
        else recovery_indicator
    )
    reentry_signal = (state.risk_tolerance[None] - perceived).clamp_min(0) * recovery[:, None]
    sensitivity = torch.as_tensor(
        reentry_sensitivity, dtype=state.agent.dtype, device=state.agent.device
    )
    if sensitivity.ndim == 0:
        sensitivity = sensitivity.expand(state.batch_size)
    recovery_decision_speed = (
        base_decision_speed + sensitivity[:, None] * reentry_signal
    ).clamp(0.002, 0.30)
    unscaled_gap = investable[..., None] * target - values
    gap_speed = torch.where(
        unscaled_gap > 0,
        recovery_decision_speed[..., None],
        base_decision_speed[..., None],
    )
    gap = unscaled_gap * gap_speed
    voluntary_sell = torch.minimum(free_after, (-gap).clamp_min(0) / state.asset[:, None, :, J.PRICE].clamp_min(EPS))
    sell = forced + voluntary_sell
    buy_value = gap.clamp_min(0)
    provider_cap = state.price_absorption[None, :, None] * cash[..., None] * target
    provider_buy = torch.minimum(buy_value + perceived[..., None] * provider_cap, provider_cap)
    buy_value = torch.where(state.liquidity_provider[None, :, None], provider_buy, buy_value)
    buy_budget = (cash - cash_buffer - margin_due).clamp_min(0)
    buy_scale = torch.minimum(torch.ones_like(buy_budget), buy_budget / buy_value.sum(-1).clamp_min(EPS))
    buy = buy_value * buy_scale[..., None] / state.asset[:, None, :, J.PRICE].clamp_min(EPS)
    mask = eligible[..., None]
    return (
        torch.where(mask, sell, 0.0),
        torch.where(mask, buy, 0.0),
        torch.where(mask, forced, 0.0),
        repayment_execution,
    )


def settle_batch(state: CUDAState, sell_orders: torch.Tensor, buy_orders: torch.Tensor, forced_orders: torch.Tensor) -> torch.Tensor:
    forced_filled = torch.zeros_like(state.agent[..., A.CASH])
    for asset in range(state.holdings.shape[2]):
        price = state.asset[:, asset, J.PRICE].clamp_min(EPS)
        sell = sell_orders[..., asset]
        buy = buy_orders[..., asset]
        affordable = state.agent[..., A.CASH].clamp_min(0) / price[:, None]
        buy = torch.minimum(buy, affordable)
        sell_requested, buy_requested = sell.sum(1), buy.sum(1)
        stabilising = torch.minimum(
            state.asset[:, asset, J.STABILISING_BUY_QUANTITY],
            state.asset[:, asset, J.REMAINING_STABILISING_CAPACITY] / price,
        )
        stabilising_sell = torch.minimum(
            state.asset[:, asset, J.STABILISING_SELL_QUANTITY],
            state.asset[:, asset, J.STABILISING_INVENTORY].clamp_min(0),
        )
        external_inventory = state.asset[:, asset, J.EXTERNAL_INVENTORY].clamp_min(0)
        external_cash = state.asset[:, asset, J.EXTERNAL_CASH].clamp_min(0)
        preliminary_demand = buy_requested + stabilising
        preliminary_supply = sell_requested + stabilising_sell
        external_sell = torch.minimum((preliminary_demand - preliminary_supply).clamp_min(0), external_inventory)
        external_buy = torch.minimum((preliminary_supply - preliminary_demand).clamp_min(0), external_cash / price)
        supply, demand = preliminary_supply + external_sell, preliminary_demand + external_buy
        matched = torch.minimum(supply, demand)
        seller_scale = torch.minimum(torch.ones_like(matched), matched / supply.clamp_min(EPS))
        buyer_scale = torch.minimum(torch.ones_like(matched), matched / demand.clamp_min(EPS))
        sell_fill, buy_fill = sell * seller_scale[:, None], buy * buyer_scale[:, None]
        forced_filled += forced_orders[..., asset] * seller_scale[:, None]
        state.holdings[..., asset] += buy_fill - sell_fill
        state.agent[..., A.CASH] += sell_fill * price[:, None] - buy_fill * price[:, None]
        stabilising_fill = stabilising * buyer_scale
        stabilising_sell_fill = stabilising_sell * seller_scale
        external_buy_fill, external_sell_fill = external_buy * buyer_scale, external_sell * seller_scale
        state.asset[:, asset, J.REMAINING_STABILISING_CAPACITY] += (stabilising_sell_fill - stabilising_fill) * price
        state.asset[:, asset, J.STABILISING_INVENTORY] += stabilising_fill - stabilising_sell_fill
        state.asset[:, asset, J.EXTERNAL_CASH] = external_cash - external_buy_fill * price + external_sell_fill * price
        state.asset[:, asset, J.EXTERNAL_INVENTORY] = external_inventory + external_buy_fill - external_sell_fill
        state.asset[:, asset, J.PENDING_DEFAULT_QUANTITY] = 0.0
    return forced_filled


def apply_deleveraging_repayments(
    state: CUDAState, repayment_target: torch.Tensor, forced_filled: torch.Tensor,
) -> CUDAState:
    protected = state.agent[..., A.CASH_REQUIRED] + state.agent[..., A.MARGIN_CALL_DUE]
    available = (state.agent[..., A.CASH] - protected).clamp_min(0)
    remaining = torch.minimum(repayment_target, available)
    remaining = torch.where(forced_filled > EPS, remaining, 0.0)
    if not bool(remaining.gt(EPS).any()):
        return state
    for feature in (A.WHOLESALE_FUNDING, A.OTHER_LIABILITIES, A.LONG_TERM_DEBT):
        payment = torch.minimum(remaining, state.agent[..., feature].clamp_min(0))
        state.agent[..., feature] -= payment
        state.agent[..., A.CASH] -= payment
        remaining -= payment
    batch_index = torch.arange(state.batch_size, device=state.agent.device)
    borrower_edges: dict[int, list[int]] = {}
    for edge, borrower in enumerate(state.borrower_index.tolist()):
        borrower_edges.setdefault(int(borrower), []).append(edge)
    for borrower, edge_list in borrower_edges.items():
        edge_count = len(edge_list)
        candidate_edges = torch.tensor(
            edge_list,
            dtype=torch.int64,
            device=state.agent.device,
        )
        used = torch.zeros((state.batch_size, edge_count), dtype=torch.bool, device=state.agent.device)
        for _ in range(edge_count):
            values = state.exposure[:, candidate_edges, E.VALUE]
            valid = (~used) & (state.exposure[:, candidate_edges, E.IS_ACTIVE] == 1) & (values > EPS)
            ranked = torch.where(valid, values, torch.full_like(values, torch.inf))
            local = ranked.argmin(1)
            edge = candidate_edges[local]
            has_edge = valid.any(1) & (remaining[:, borrower] > EPS)
            exposure = state.exposure[batch_index, edge, E.VALUE]
            payment = torch.where(has_edge, torch.minimum(torch.minimum(remaining[:, borrower], exposure), state.agent[:, borrower, A.CASH].clamp_min(0)), 0.0)
            lender = state.lender_index[edge]
            layer = state.exposure_type_index[edge]
            state.agent[:, borrower, A.CASH] -= payment
            state.agent[batch_index, lender, A.CASH] += payment
            repo = layer == 0
            state.agent[:, borrower, A.REPO_BORROWING] -= torch.where(repo, payment, 0.0)
            state.agent[:, borrower, A.INTERBANK_BORROWING] -= torch.where(repo, 0.0, payment)
            state.agent[batch_index, lender, A.REVERSE_REPO_ASSETS] -= torch.where(repo, payment, 0.0)
            state.agent[batch_index, lender, A.INTERBANK_LOAN_ASSETS] -= torch.where(repo, 0.0, payment)
            fraction = torch.where(has_edge, ((exposure - payment) / exposure.clamp_min(EPS)).clamp_min(0), 1.0)
            state.exposure[batch_index, edge, E.VALUE] = exposure - payment
            state.exposure[batch_index, edge, E.COLLATERAL_QUANTITY] *= torch.where(repo, fraction, 1.0)
            state.exposure[batch_index, edge, E.COLLATERAL_VALUE] *= torch.where(repo, fraction, 1.0)
            state.exposure[batch_index, edge, E.IS_ACTIVE] = torch.where(has_edge & ((exposure - payment) <= EPS), 0.0, state.exposure[batch_index, edge, E.IS_ACTIVE])
            remaining[:, borrower] -= payment
            used[batch_index, local] = True
    state.encumbered.zero_()
    for asset in range(state.holdings.shape[2]):
        collateral = state.exposure[..., E.COLLATERAL_QUANTITY] * (state.collateral_asset_index == asset)[None] * (state.exposure_type_index == 0)[None] * (state.exposure[..., E.IS_ACTIVE] == 1)
        state.encumbered[..., asset].scatter_add_(1, state.borrower_index.expand(state.batch_size, -1), collateral)
    return state


def replenish_stabilising_capacity(
    state: CUDAState,
    capacity_recovery_rate: torch.Tensor | float = 0.002,
) -> CUDAState:
    initial = state.asset[..., J.INITIAL_STABILISING_CAPACITY]
    remaining = state.asset[..., J.REMAINING_STABILISING_CAPACITY]
    rate = torch.as_tensor(
        capacity_recovery_rate, dtype=state.asset.dtype, device=state.asset.device
    )
    if rate.ndim == 0:
        rate = rate.expand(state.batch_size)
    replenishment = rate[:, None] * (initial - remaining).clamp_min(0)
    state.asset[..., J.CAPACITY_REPLENISHMENT] = replenishment
    state.asset[..., J.REMAINING_STABILISING_CAPACITY] = torch.where(
        remaining <= initial,
        torch.minimum(remaining + replenishment, initial),
        remaining,
    )
    return state


def apply_recovery_balance_sheet_rebuilding(
    state: CUDAState,
    initial_assets: torch.Tensor,
    initial_equity: torch.Tensor,
    recovery_indicator: torch.Tensor,
    recovery_rate: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Rebuild viable agents' gross assets during detected or dated recovery.

    The model's bilateral lending kernel can restore funding links, but a
    closed network cannot recreate gross claims on the outside economy after
    crisis write-downs and liquidations.  This kernel represents bounded
    post-crisis credit expansion/deposit return.  It moves each surviving
    balance sheet toward (never beyond) its own pre-crisis asset level and
    finances the addition at that agent's pre-crisis capital ratio.  The
    resulting asset, liability and equity changes therefore balance exactly
    and do not mechanically alter leverage.

    Returns the gross asset addition by simulation replica for diagnostics.
    """
    rate = torch.as_tensor(
        recovery_rate,
        dtype=state.agent.dtype,
        device=state.agent.device,
    ).clamp(0.0, 0.005)
    if rate.ndim == 0:
        rate = rate.expand(state.batch_size)
    recovery = torch.as_tensor(
        recovery_indicator,
        dtype=state.agent.dtype,
        device=state.agent.device,
    ).clamp(0.0, 1.0)
    if recovery.ndim == 0:
        recovery = recovery.expand(state.batch_size)
    eligible = (
        recovery[:, None].gt(0.0)
        & state.agent[..., A.DEFAULT_STATUS].eq(0)
        & state.agent[..., A.ORDINARY_TRADING_ELIGIBLE].eq(1)
    )
    gap = (
        initial_assets.to(state.agent.device)
        - state.agent[..., A.TOTAL_ASSETS]
    ).clamp_min(0.0)
    addition = torch.where(
        eligible,
        gap * rate[:, None] * recovery[:, None],
        torch.zeros_like(gap),
    )
    capital_ratio = (
        initial_equity.to(state.agent.device).clamp_min(0.0)
        / initial_assets.to(state.agent.device).clamp_min(EPS)
    ).clamp(0.02, 0.25)
    retained_capital = addition * capital_ratio
    state.agent[..., A.CASH] += addition
    state.agent[..., A.OTHER_LIABILITIES] += (
        addition - retained_capital
    ).clamp_min(0.0)
    recompute_balance_sheets(state)
    return addition.sum(1)


def apply_price_impact(
    state: CUDAState, sell_orders: torch.Tensor, buy_orders: torch.Tensor,
    *, shock_indicator: torch.Tensor, recovery_indicator: torch.Tensor,
    connectedness: torch.Tensor, calibration: torch.Tensor,
    policy_support: torch.Tensor, demand_multiplier: torch.Tensor,
    public_crisis: torch.Tensor,
    market_stress_weight: torch.Tensor | None = None,
    stabilising_participation_rate: torch.Tensor | float = 0.20,
    market_depth_price_impact_scale: torch.Tensor | float = 1.0,
    innovation: torch.Tensor | None = None,
) -> CUDAState:
    sell = sell_orders.sum(1) + state.asset[..., J.PENDING_DEFAULT_QUANTITY]
    buy = buy_orders.sum(1)
    discount = ((state.asset[..., J.INITIAL_PRICE] - state.asset[..., J.PRICE]) / state.asset[..., J.INITIAL_PRICE].clamp_min(EPS)).clamp_min(0)
    crisis_demand_multiplier = 0.25 + 0.75 * (1 - public_crisis[:, None])
    capacity_quantity = state.asset[..., J.REMAINING_STABILISING_CAPACITY] / state.asset[..., J.PRICE].clamp_min(EPS)
    stabilising = (capacity_quantity * demand_multiplier[:, None] * discount * crisis_demand_multiplier).clamp_min(0)
    stabilising = torch.minimum(stabilising, capacity_quantity)
    participation = torch.as_tensor(
        stabilising_participation_rate,
        dtype=state.asset.dtype,
        device=state.asset.device,
    )
    if participation.ndim == 0:
        participation = participation.expand(state.batch_size)
    stabilising = torch.minimum(
        stabilising,
        participation[:, None] * state.asset[..., J.MARKET_DEPTH].clamp_min(EPS),
    )
    premium = (
        state.asset[..., J.PRICE] - state.asset[..., J.FUNDAMENTAL_PRICE]
    ) / state.asset[..., J.FUNDAMENTAL_PRICE].clamp_min(EPS)
    stabilising_sell = torch.where(
        premium > 0.02,
        torch.minimum(
            state.asset[..., J.STABILISING_INVENTORY].clamp_min(0),
            0.10 * state.asset[..., J.MARKET_DEPTH].clamp_min(EPS),
        ),
        0.0,
    )
    buy = buy + stabilising
    sell = sell + stabilising_sell
    state.asset[..., J.STABILISING_BUY_QUANTITY] = stabilising
    state.asset[..., J.STABILISING_SELL_QUANTITY] = stabilising_sell
    state.asset[..., J.SELL_ORDER_QUANTITY] = sell
    state.asset[..., J.BUY_ORDER_QUANTITY] = buy
    imbalance = sell - buy
    depth = (state.asset[..., J.MARKET_DEPTH] * policy_support[:, None]).clamp_min(EPS)
    impact_scale = torch.as_tensor(
        market_depth_price_impact_scale,
        dtype=state.asset.dtype,
        device=state.asset.device,
    ).clamp(0.0, 2.00)
    if impact_scale.ndim == 0:
        impact_scale = impact_scale.expand(state.batch_size)
    direct = (
        -impact_scale[:, None]
        * state.asset[..., J.PRICE_IMPACT_PARAMETER]
        * imbalance
        / depth
    )
    calibration = (
        calibration[None].expand(state.batch_size, -1, -1)
        if calibration.ndim == 2
        else calibration
    )
    lower, upper = calibration[..., 6], calibration[..., 7]
    direct = torch.maximum(torch.minimum(direct, upper), lower)
    # use narrow daily impact limits in calm observations, progressively
    # releasing the empirically calibrated tail caps as crisis intensity rises.
    crisis_weight = (
        ((public_crisis - 0.10) / 0.40).clamp(0.0, 1.0)
        if market_stress_weight is None
        else market_stress_weight.clamp(0.0, 1.0)
    )[:, None]
    # the 2006 observations are the fitted balance-sheet baseline.  keep only
    # a tenth of a basis point of endogenous daily drift there; ordinary
    # fundamental growth still operates, while a persistent inventory
    # imbalance cannot compound into a synthetic pre-gfc drawdown.
    calm_cap = torch.full_like(direct, 0.00001)
    tail_cap = torch.maximum(lower.abs(), upper.abs())
    # the empirical tail bounds are safeguards for an exceptional one-day
    # return, not a daily target for persistent order imbalance.  using the
    # raw 4--10% tail bound as the endogenous-impact cap made forced selling
    # hit that bound on consecutive days, producing 60--80% price collapses
    # before the acute gfc window and mechanically defaulting most agents.
    # limit persistent endogenous impact to 1.5 per cent of the one-day tail
    # bound and let the calibrated market-depth scale control that limit.  a
    # scale of one therefore permits roughly 0.06--0.15% daily endogenous moves;
    # lower-depth-impact candidates receive proportionally smaller caps.
    crisis_impact_cap = torch.maximum(
        calm_cap,
        0.015 * impact_scale[:, None] * tail_cap,
    )
    effective_cap = calm_cap + crisis_weight * (
        crisis_impact_cap - calm_cap
    ).clamp_min(0.0)
    direct = direct.clamp(min=-effective_cap, max=effective_cap)
    sensitivity = calibration[..., 5]
    spillover = (
        torch.bmm(connectedness, direct[..., None]).squeeze(-1)
        * sensitivity
        * impact_scale[:, None]
    )
    spillover = spillover.clamp(-0.15, 0.15)
    # connectedness transmits an existing price move; it must not bypass the
    # market-regime cap applied to the originating imbalance. previously the
    # direct leg was calm-capped and then an independently capped spillover
    # was added, allowing moderate 2006 signals to compound into a crash.
    endogenous_market_impact = (direct + spillover).clamp(
        min=-effective_cap,
        max=effective_cap,
    )
    previous_shock = state.asset[..., J.PREVIOUS_SHOCK_INDICATOR].clamp(0, 1)
    shock_entry = (shock_indicator - previous_shock).clamp_min(0)
    daily_growth = torch.pow(1.0 + calibration[..., 4], 1.0 / 252.0) - 1.0
    state.asset[..., J.FUNDAMENTAL_PRICE] *= 1.0 + daily_growth
    gap = torch.log(
        state.asset[..., J.FUNDAMENTAL_PRICE].clamp_min(EPS)
        / state.asset[..., J.PRICE].clamp_min(EPS)
    ).clamp(-0.50, 0.75)
    fundamental = (
        calibration[..., 0] * shock_entry
        + calibration[..., 1] * shock_indicator
        + calibration[..., 2] * gap
        + calibration[..., 3] * recovery_indicator[:, None] * gap.clamp_min(0)
    )
    fundamental = fundamental.clamp(-0.02, 0.02)
    state.asset[..., J.PREVIOUS_SHOCK_INDICATOR] = shock_indicator
    # the diffusion is independent of order-flow impact and therefore must not
    # be clipped by the calm endogenous-impact cap. adding it here gives calm
    # periods a genuine discrete geometric-brownian price process while the
    # regime cap continues to constrain only endogenous fire-sale pressure.
    diffusion = (
        torch.zeros_like(endogenous_market_impact)
        if innovation is None
        else innovation
    )
    total_return = fundamental + endogenous_market_impact + diffusion
    total_return = torch.maximum(torch.minimum(total_return, upper), lower)
    state.asset[..., J.PRICE_RETURN] = total_return
    state.asset[..., J.PRICE] = (state.asset[..., J.PRICE] * (1 + total_return)).clamp_min(0.01)
    net_sell = imbalance.clamp_min(0)
    depth_loss = (
        0.25
        * impact_scale[:, None]
        * net_sell
        / state.asset[..., J.OUTSTANDING_QUANTITY].clamp_min(EPS)
        * (0.01 + 0.99 * crisis_weight)
    ).clamp(0, 0.10)
    state.asset[..., J.MARKET_DEPTH] *= 1 - depth_loss
    return state


def detect_defaults(
    state: CUDAState,
    *,
    include_margin: bool = True,
    equity_buffer_sensitivity: torch.Tensor | float = 0.0,
    default_enabled: torch.Tensor | None = None,
    funding_default_eligible: torch.Tensor | None = None,
) -> torch.Tensor:
    eligible = state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] == 1
    systemic_eligible = eligible
    if default_enabled is not None:
        systemic_eligible = eligible & default_enabled[:, None]
    # a small maturity mismatch is an arrear/rollover shortfall, not immediate
    # insolvency. require an economically material funding gap before default;
    # otherwise tiny calm-period repayment differences destroy entire repo
    # networks on the first tick.
    material_funding_shortfall = (
        state.agent[..., A.FUNDING_SHORTFALL]
        > 0.01 * state.agent[..., A.TOTAL_ASSETS].clamp_min(EPS)
    )
    if funding_default_eligible is not None:
        # a single failed maturity payment is an arrear, not an institutional
        # failure. the runner supplies an agent-level persistence gate so only
        # a sustained liquidity shortfall can cancel all bilateral contracts.
        material_funding_shortfall &= funding_default_eligible.to(
            device=state.agent.device, dtype=torch.bool
        )
    total_assets = state.agent[..., A.TOTAL_ASSETS].clamp_min(EPS)
    # a tiny unpaid coupon or margin residual is an operational arrear, not a
    # failed institution.  requiring a material balance-sheet share avoids a
    # numerical penny triggering an all-or-nothing network cascade.
    liquidity = material_funding_shortfall | (
        state.agent[..., A.UNPAID_FUNDING_COST] > 0.005 * total_assets
    )
    if include_margin:
        liquidity |= (
            state.agent[..., A.UNPAID_MARGIN_CALL] > 0.01 * total_assets
        )
    buffer_scale = torch.as_tensor(
        equity_buffer_sensitivity, dtype=state.agent.dtype, device=state.agent.device
    ).clamp(0.0, 0.05)
    if buffer_scale.ndim == 0:
        buffer_scale = buffer_scale.expand(state.batch_size)
    equity_buffer = buffer_scale[:, None] * state.agent[..., A.TOTAL_ASSETS].clamp_min(0)
    # genuine book insolvency remains possible outside a classified systemic
    # crisis. buffer and liquidity defaults are systemic-stress mechanisms and
    # must not be unlocked merely because a smoothed warning probability
    # crosses an arbitrary value for one day.
    insolvent = eligible & (state.agent[..., A.EQUITY] <= 0.0)
    systemic_defaults = systemic_eligible & (
        (state.agent[..., A.EQUITY] <= equity_buffer) | liquidity
    )
    defaults = insolvent | systemic_defaults
    state.agent[..., A.DEFAULT_STATUS] = torch.maximum(state.agent[..., A.DEFAULT_STATUS], defaults.to(state.agent.dtype))
    state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] = torch.where(defaults, 0.0, state.agent[..., A.ORDINARY_TRADING_ELIGIBLE])
    return defaults


def apply_emergency_liquidity_facility(
    state: CUDAState,
    eligible: torch.Tensor,
    remaining_capacity: torch.Tensor,
) -> torch.Tensor:
    """Bridge a persistent maturity arrear without creating fictitious equity.

    The facility replaces an unpaid private funding maturity with a capped
    official-sector liability. Cash and ``OTHER_LIABILITIES`` therefore rise
    by the same amount, leaving net worth unchanged. Truly insolvent agents
    remain ineligible and continue through the ordinary default cascade.
    """
    if eligible.shape != state.agent[..., A.FUNDING_SHORTFALL].shape:
        raise ValueError("Emergency-liquidity eligibility must be agent-shaped.")
    if remaining_capacity.shape != eligible.shape:
        raise ValueError("Emergency-liquidity capacity must be agent-shaped.")
    solvent = state.agent[..., A.EQUITY].gt(0.0)
    active = state.agent[..., A.DEFAULT_STATUS].eq(0)
    requested = torch.where(
        eligible.to(dtype=torch.bool, device=state.agent.device)
        & solvent
        & active,
        state.agent[..., A.FUNDING_SHORTFALL].clamp_min(0.0),
        torch.zeros_like(state.agent[..., A.FUNDING_SHORTFALL]),
    )
    support = torch.minimum(requested, remaining_capacity.clamp_min(0.0))
    state.agent[..., A.CASH] += support
    state.agent[..., A.OTHER_LIABILITIES] += support
    state.agent[..., A.FUNDING_SHORTFALL] = (
        state.agent[..., A.FUNDING_SHORTFALL] - support
    ).clamp_min(0.0)
    recompute_balance_sheets(state)
    return support


def apply_policy_driven_balance_sheet_expansion(
    state: CUDAState,
    crisis_probability: torch.Tensor,
    policy_expansion_intensity: torch.Tensor | float,
    eligible: torch.Tensor,
    remaining_capacity: torch.Tensor,
) -> torch.Tensor:
    """Credit-line drawdowns and emergency-lending expansion during acute
    stress, matched against ``OTHER_LIABILITIES`` -- the mechanism's missing
    counterpart to the model's existing contraction-only channels.

    Real balance sheets do not just shrink under stress: precautionary
    credit-line drawdowns and central-bank facility usage can GROW a bank's
    balance sheet even while risk stress rises (observed directly during
    COVID-19: euro-area significant-institution total assets rose ~8% while
    every other channel in this model can only contract). ``CASH`` and
    ``OTHER_LIABILITIES`` rise by the identical amount, leaving equity and
    the model's other stress mechanics (haircut, rollover, deleveraging)
    completely unaffected -- this only adds a channel that was structurally
    absent, it does not remove any existing one.

    ``crisis_probability`` is the caller-supplied scaling signal -- as of
    balance_sheet_v12 (2026-07-31) this is ``policy_support_level``, an
    attack-fast/release-slow envelope over the exogenous crisis-probability
    signal (see runner.py), not the raw per-tick value, so support persists
    into early recovery and decays gradually rather than switching off the
    instant crisis probability declines. Still event-agnostic and still
    scaled by a single calibrated coefficient. At
    ``policy_expansion_intensity == 0`` (the baseline default) this is a
    complete no-op, so it does not alter any already-calibrated result.

    Requested draws are scaled off each agent's PRE-CRISIS (initial) total
    assets, not the current, already-expanded balance -- scaling off a
    moving current-tick base would let sustained elevated crisis probability
    compound into unbounded growth over a long event. The caller is
    responsible for tracking ``remaining_capacity`` cumulatively across
    ticks (mirroring ``apply_emergency_liquidity_facility``'s
    ``facility_remaining`` pattern) so the total draw over the whole event
    is hard-capped at a fixed multiple of initial assets, however long the
    crisis persists.
    """
    scale = crisis_probability if crisis_probability.dim() > 1 else crisis_probability[:, None]
    intensity = (
        policy_expansion_intensity
        if torch.is_tensor(policy_expansion_intensity)
        else torch.as_tensor(policy_expansion_intensity, dtype=state.agent.dtype, device=state.agent.device)
    )
    if intensity.dim() == 1:
        intensity = intensity[:, None]
    requested = (
        state.agent[..., A.TOTAL_ASSETS].clamp_min(0.0)
        * scale
        * intensity
        * eligible.to(state.agent.dtype)
    )
    draw = torch.minimum(requested, remaining_capacity.clamp_min(0.0))
    state.agent[..., A.CASH] = state.agent[..., A.CASH] + draw
    state.agent[..., A.OTHER_LIABILITIES] = state.agent[..., A.OTHER_LIABILITIES] + draw
    recompute_balance_sheets(state)
    return draw


def update_policy_support_level(
    previous_level: torch.Tensor,
    crisis_probability: torch.Tensor,
    decay_speed: torch.Tensor | float,
) -> torch.Tensor:
    """Attack-fast, release-slow policy-support envelope (balance_sheet_v12).

    Tracks ``crisis_probability`` while it is rising or elevated (the
    envelope can never fall below the current crisis-probability reading),
    then decays at ``decay_speed`` per tick once crisis probability itself
    declines, instead of every downstream policy channel switching off the
    instant crisis probability does. At ``decay_speed == 0`` the envelope
    never falls once triggered (maximal persistence); this is a well-defined
    limit, not a special case, since every consumer of this envelope is
    itself gated by policy_expansion_intensity == 0 at the true baseline.
    """
    decay = (
        decay_speed if torch.is_tensor(decay_speed)
        else torch.as_tensor(
            decay_speed, dtype=previous_level.dtype, device=previous_level.device
        )
    )
    return torch.maximum(crisis_probability, previous_level - decay)


def policy_adjusted_deleveraging_speed(
    base_speed: torch.Tensor,
    policy_intensity_fraction: torch.Tensor,
    policy_support_level: torch.Tensor,
    relief_cap: float,
) -> torch.Tensor:
    """Temporary regulatory relief: slows, but never eliminates, forced
    deleveraging execution speed while policy support is active.

    ``base_speed`` (deleveraging_execution_speed, one of the 13 frozen GFC
    parameters) is returned unchanged whenever ``policy_intensity_fraction``
    or ``policy_support_level`` is zero. The reduction is capped at
    ``relief_cap`` (e.g. 0.5) so full calibrated intensity and full support
    can slow deleveraging by at most that fraction, never switch it off.
    """
    suppression = (
        1.0 - relief_cap * policy_intensity_fraction * policy_support_level
    ).clamp(1.0 - relief_cap, 1.0)
    return base_speed * suppression


def policy_adjusted_credit_loss_intensity(
    base_intensity: torch.Tensor,
    guarantee_coverage: torch.Tensor,
    policy_support_level: torch.Tensor,
) -> torch.Tensor:
    """Credit guarantee: reduces RECOGNISED credit impairment during the
    guarantee period without eliminating underlying borrower distress.

    ``base_intensity`` (credit_loss_write_down_intensity, one of the 13
    frozen GFC parameters) is returned unchanged whenever
    ``guarantee_coverage`` or ``policy_support_level`` is zero.
    ``guarantee_coverage`` is a coverage FRACTION in [0, 1]; at
    guarantee_coverage == 1 and policy_support_level == 1, recognised
    impairment is fully suppressed for that tick.
    """
    suppression = (1.0 - guarantee_coverage * policy_support_level).clamp(0.0, 1.0)
    return base_intensity * suppression


def ai_sentiment_effective_mechanism_weight(
    systemic_mechanism_weight: torch.Tensor,
    sentiment_score: torch.Tensor,
    sensitivity: torch.Tensor | float,
) -> torch.Tensor:
    """balance_sheet_v11_AI: nudges the existing regime-driven empirical-
    pressure intensity dial using LLM-scored real-world news sentiment,
    rather than introducing a separate parallel pressure channel.

    ``systemic_mechanism_weight`` is the same continuous [0, 1] intensity
    dial produced by ``regime_mechanism_weight`` that already scales how
    strongly the empirical FundSI/regime-derived constraint targets bite
    (see runner.py's tick loop). ``sentiment_score`` is a precomputed,
    per-tick value in [-1, 1] (positive = stressful, negative = calming),
    built offline from real, dated GFC news events
    (08_llm_sentiment_extension/) and looked up per tick exactly like any
    other precompiled empirical series -- it is not a live per-agent LLM
    call inside the simulation loop, which is not tensorisable at
    calibration/validation batch scale.

    At ``sensitivity == 0`` (the baseline default, and the value for the
    unmodified balance_sheet_v11 specification) this returns
    ``systemic_mechanism_weight`` completely unchanged, regardless of
    ``sentiment_score`` -- an exact no-op, the same guarantee every other
    additive mechanism in this module provides.
    """
    sens = (
        sensitivity if torch.is_tensor(sensitivity)
        else torch.as_tensor(
            sensitivity, dtype=systemic_mechanism_weight.dtype,
            device=systemic_mechanism_weight.device,
        )
    )
    return (systemic_mechanism_weight + sens * sentiment_score).clamp(0.0, 1.0)


def rollover_funding(
    state: CUDAState, uniform_pool: torch.Tensor, cursor: torch.Tensor,
    crisis: torch.Tensor, rollover_multiplier: torch.Tensor,
    sensitivity_scale: torch.Tensor,
    channel_capacity: torch.Tensor | None = None,
    liquidity_hoarding_pressure: torch.Tensor | None = None,
    collateral_coverage: torch.Tensor | None = None,
    acute_secured_rollover_floor: torch.Tensor | float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact seeded maturity and sequential repayment semantics.

    Returns ``(cursor, rolled_repo_value, rolled_interbank_value)``. The
    latter two are per-replica GROSS FLOW diagnostics -- the outstanding
    value of maturing edges that were successfully rolled over this tick,
    summed across all eligible edges -- as distinct from the existing
    repo_stock/interbank_stock diagnostics, which are STOCK levels (current
    outstanding balance). Observed EONIA/SOFR "transaction volume" series
    are flows; comparing them against a stock level is a measurement
    mismatch this exposes a genuine flow analogue for (2026-08-02).
    """
    active = (state.exposure[..., E.IS_ACTIVE] == 1) & (state.exposure[..., E.VALUE] > EPS)
    rolled_repo_value = torch.zeros(state.batch_size, dtype=state.agent.dtype, device=state.agent.device)
    rolled_interbank_value = torch.zeros(state.batch_size, dtype=state.agent.dtype, device=state.agent.device)
    state.exposure[..., E.TICKS_TO_MATURITY] = torch.where(
        active, (state.exposure[..., E.TICKS_TO_MATURITY] - 1).clamp_min(0),
        state.exposure[..., E.TICKS_TO_MATURITY],
    )
    eligible_matrix = (
        active
        & state.exposure[..., E.TICKS_TO_MATURITY].le(0)
        & state.agent[
            :, state.lender_index, A.DEFAULT_STATUS
        ].eq(0)
        & state.agent[
            :, state.borrower_index, A.DEFAULT_STATUS
        ].eq(0)
    )
    # one device-to-host synchronisation identifies the small set of
    # facilities maturing today.  the previous implementation synchronised
    # once for every edge on every tick, leaving the gpu mostly idle.
    eligible_edge_tensor = torch.where(eligible_matrix.any(dim=0))[0]
    eligible_edges = eligible_edge_tensor.tolist()
    eligible_lenders = state.lender_index[eligible_edge_tensor].tolist()
    eligible_borrowers = state.borrower_index[eligible_edge_tensor].tolist()
    eligible_layers = state.exposure_type_index[eligible_edge_tensor].tolist()
    for edge, lender, borrower, layer in zip(
        eligible_edges,
        eligible_lenders,
        eligible_borrowers,
        eligible_layers,
        strict=True,
    ):
        eligible = eligible_matrix[:, edge]
        lev_l = (state.agent[:, lender, A.LEVERAGE] / state.agent[:, lender, A.MAX_LEVERAGE].clamp_min(EPS) - 0.75).clamp(0, 1)
        lev_b = (state.agent[:, borrower, A.LEVERAGE] / state.agent[:, borrower, A.MAX_LEVERAGE].clamp_min(EPS) - 0.75).clamp(0, 1)
        target_l = state.agent[:, lender, A.BASE_LIQUIDITY_BUFFER_TARGET].clamp_min(EPS)
        target_b = state.agent[:, borrower, A.BASE_LIQUIDITY_BUFFER_TARGET].clamp_min(EPS)
        liq_l = ((target_l - state.agent[:, lender, A.CASH].clamp_min(0) / state.agent[:, lender, A.TOTAL_ASSETS].clamp_min(EPS)) / target_l).clamp(0, 1)
        liq_b = ((target_b - state.agent[:, borrower, A.CASH].clamp_min(0) / state.agent[:, borrower, A.TOTAL_ASSETS].clamp_min(EPS)) / target_b).clamp(0, 1)
        stress = (0.55 * crisis + 0.25 * (0.60 * lev_l + 0.40 * liq_l) + 0.20 * (0.60 * lev_b + 0.40 * liq_b)).clamp(0, 1)
        edge_capacity = (
            torch.ones_like(crisis)
            if channel_capacity is None
            else channel_capacity[:, edge].clamp(0.0, 1.25)
        )
        lender_hoarding = (
            torch.zeros_like(crisis)
            if liquidity_hoarding_pressure is None
            else liquidity_hoarding_pressure[:, lender].clamp(0.0, 1.0)
        )
        lender_hoarding_weight = (
            0.50 + 0.50 * state.liquidity_strategy[lender]
        )
        empirical_rollover_modifier = (
            1.0 - 0.40 * lender_hoarding * lender_hoarding_weight
        ).clamp(0.60, 1.0)
        edge_collateral_coverage = (
            torch.ones_like(crisis)
            if collateral_coverage is None
            else collateral_coverage[:, edge].clamp(0.0, 1.0)
        )
        probability = (
            state.exposure[:, edge, E.BASE_ROLLOVER_PROBABILITY]
            * rollover_multiplier
            * edge_capacity
            * empirical_rollover_modifier
            * edge_collateral_coverage
            - state.exposure[:, edge, E.ROLLOVER_SENSITIVITY]
            * sensitivity_scale
            * stress
        ).clamp(0, 1)
        if layer == 0:
            rollover_floor = torch.as_tensor(
                acute_secured_rollover_floor,
                dtype=state.agent.dtype,
                device=state.agent.device,
            ).clamp(0.60, 0.98)
            if rollover_floor.ndim == 0:
                rollover_floor = rollover_floor.expand(state.batch_size)
            # existing repo relationships can still refinance maturing
            # principal during acute stress. this is contractual rollover,
            # not new or replacement lending.
            probability = torch.where(
                crisis >= 0.50,
                torch.maximum(probability, rollover_floor),
                # functioning secured markets continuously refinance existing
                # relationships outside acute stress. this is not new lending.
                torch.maximum(probability, torch.full_like(probability, 0.995)),
            )
        draws = uniform_pool[cursor.clamp_max(uniform_pool.numel() - 1)]
        cursor = cursor + eligible.to(torch.int64)
        rolled = eligible & (draws < probability)
        state.exposure[:, edge, E.TICKS_TO_MATURITY] = torch.where(rolled, state.exposure[:, edge, E.MATURITY_INTERVAL_TICKS], state.exposure[:, edge, E.TICKS_TO_MATURITY])
        withdraw = eligible & ~rolled
        # a failed rollover is a partial net funding withdrawal, not automatic
        # cancellation of the whole bilateral facility. in calm conditions the
        # maturing balance is refinanced; stress and the calibrated sensitivity
        # determine the fraction that actually leaves the secured-funding market.
        withdrawal_fraction = (
            0.08 * stress * sensitivity_scale
        ).clamp(0.0, 0.75)
        requested = torch.where(
            withdraw,
            state.exposure[:, edge, E.VALUE] * withdrawal_fraction,
            0.0,
        )
        # bound repeated maturity withdrawals by an event-level share of the
        # original facility. this prevents a modest per-renewal haircut from
        # compounding mechanically into near-total market disappearance.
        cumulative_cap = (
            state.exposure[:, edge, E.INITIAL_VALUE].clamp_min(0.0)
            * (0.05 + 0.40 * sensitivity_scale.clamp(0.0, 1.0))
        )
        remaining_cap = (
            cumulative_cap
            - state.exposure[:, edge, E.CUMULATIVE_FUNDING_WITHDRAWAL]
        ).clamp_min(0.0)
        requested = torch.minimum(requested, remaining_cap)
        paid = torch.minimum(requested, state.agent[:, borrower, A.CASH].clamp_min(0))
        # outside acute stress, any requested amount that cannot be repaid is
        # contractually refinanced and remains outstanding. only an acute
        # funding gap is a liquidity-default trigger.
        shortfall = torch.where(crisis >= 0.50, requested - paid, 0.0)
        state.agent[:, borrower, A.CASH] -= paid
        state.agent[:, lender, A.CASH] += paid
        borrower_feature, lender_feature = (
            (A.REPO_BORROWING, A.REVERSE_REPO_ASSETS)
            if layer == 0
            else (A.INTERBANK_BORROWING, A.INTERBANK_LOAN_ASSETS)
        )
        state.agent[:, borrower, borrower_feature] = (state.agent[:, borrower, borrower_feature] - paid).clamp_min(0)
        state.agent[:, lender, lender_feature] = (state.agent[:, lender, lender_feature] - paid).clamp_min(0)
        before = state.exposure[:, edge, E.VALUE].clone()
        rolled_amount = torch.where(rolled, before, torch.zeros_like(before))
        if layer == 0:
            rolled_repo_value = rolled_repo_value + rolled_amount
        else:
            rolled_interbank_value = rolled_interbank_value + rolled_amount
        fraction = ((before - paid) / before.clamp_min(EPS)).clamp_min(0)
        state.exposure[:, edge, E.VALUE] = before - paid
        if layer == 0:
            state.exposure[:, edge, E.COLLATERAL_QUANTITY] *= fraction
            state.exposure[:, edge, E.COLLATERAL_VALUE] *= fraction
        state.exposure[:, edge, E.CUMULATIVE_FUNDING_WITHDRAWAL] += paid
        state.agent[:, borrower, A.FUNDING_SHORTFALL] += shortfall
        reset = withdraw & (shortfall <= EPS) & (state.exposure[:, edge, E.VALUE] > EPS)
        state.exposure[:, edge, E.TICKS_TO_MATURITY] = torch.where(reset, state.exposure[:, edge, E.MATURITY_INTERVAL_TICKS], state.exposure[:, edge, E.TICKS_TO_MATURITY])
    state.encumbered.zero_()
    for asset in range(state.holdings.shape[2]):
        values = state.exposure[..., E.COLLATERAL_QUANTITY] * (state.collateral_asset_index == asset)[None] * (state.exposure_type_index == 0)[None] * (state.exposure[..., E.IS_ACTIVE] == 1)
        state.encumbered[..., asset].scatter_add_(1, state.borrower_index.expand(state.batch_size, -1), values)
    return cursor, rolled_repo_value, rolled_interbank_value


def restore_channel_lending(
    state: CUDAState,
    channel_capacity: torch.Tensor,
    initial_collateral_quantity: torch.Tensor,
    *,
    crisis: torch.Tensor,
    recovery: torch.Tensor,
    bailout_agents: torch.Tensor | None = None,
    recovery_rate: torch.Tensor | float = 0.002,
    liquidity_hoarding_pressure: torch.Tensor | None = None,
) -> CUDAState:
    """Originate replacement funding subject to edge and lender capacity."""
    batch_index = torch.arange(state.batch_size, device=state.agent.device)
    capacity = channel_capacity.clamp(0.0, 1.25)
    if bailout_agents is not None:
        affected = (
            bailout_agents[:, state.lender_index]
            | bailout_agents[:, state.borrower_index]
        )
        guaranteed = capacity + 0.25 * (1.0 - capacity).clamp_min(0.0)
        capacity = torch.where(affected, guaranteed, capacity)
    rate = torch.as_tensor(
        recovery_rate, dtype=state.agent.dtype, device=state.agent.device
    ).clamp(0.0, 0.05)
    if rate.ndim == 0:
        rate = rate.expand(state.batch_size)
    recovery_value = recovery.to(state.agent.dtype)
    calm_origination = 0.015 * (1.0 - crisis).clamp(0.0, 1.0)
    recovery_origination = recovery_value * (0.010 + rate)
    origination_rate = torch.where(
        crisis >= 0.50,
        torch.zeros_like(crisis),
        calm_origination + recovery_origination,
    ).clamp(0.0, 0.05)
    if not bool(origination_rate.gt(0.0).any()):
        return state
    initial = state.exposure[..., E.INITIAL_VALUE].clamp_min(0.0)
    target = initial * capacity
    if not bool(
        target.gt(state.exposure[..., E.VALUE] + EPS).any()
    ):
        return state
    lender_edges: dict[int, list[int]] = {}
    for edge, lender in enumerate(state.lender_index.tolist()):
        lender_edges.setdefault(int(lender), []).append(edge)
    for lender, edge_list in lender_edges.items():
        edge_indexes = torch.tensor(
            edge_list,
            dtype=torch.int64,
            device=state.agent.device,
        )
        lender_initial = initial[:, edge_indexes].sum(1)
        lender_capacity = (
            capacity[:, edge_indexes] * initial[:, edge_indexes]
        ).sum(1) / lender_initial.clamp_min(EPS)
        lender_cap = lender_initial * lender_capacity
        current_total = state.exposure[:, edge_indexes, E.VALUE].sum(1)
        lender_headroom = (lender_cap - current_total).clamp_min(0.0)
        lender_cash = state.agent[:, lender, A.CASH].clamp_min(0.0)
        lender_available = torch.minimum(lender_headroom, lender_cash)
        lender_hoarding = (
            torch.zeros(state.batch_size, dtype=state.agent.dtype, device=state.agent.device)
            if liquidity_hoarding_pressure is None
            else liquidity_hoarding_pressure[:, lender].clamp(0.0, 1.0)
        )
        lender_hoarding_weight = (
            0.50 + 0.50 * state.liquidity_strategy[lender]
        )
        new_lending_modifier = (
            1.0 - 0.40 * lender_hoarding * lender_hoarding_weight
        ).clamp(0.60, 1.0)
        for edge in edge_list:
            borrower = int(state.borrower_index[edge])
            gap = (target[:, edge] - state.exposure[:, edge, E.VALUE]).clamp_min(0.0)
            addition = torch.minimum(
                gap * origination_rate * new_lending_modifier, lender_available
            )
            addition = torch.where(
                (state.agent[:, lender, A.DEFAULT_STATUS] == 0)
                & (state.agent[:, borrower, A.DEFAULT_STATUS] == 0),
                addition,
                0.0,
            )
            repo = int(state.exposure_type_index[edge]) == 0
            if repo:
                asset = int(state.collateral_asset_index[edge])
                price = state.asset[:, asset, J.PRICE].clamp_min(EPS)
                haircut = state.asset[
                    :, asset, J.COLLATERAL_HAIRCUT
                ].clamp(0.0, 0.95)
                free_collateral = (
                    state.holdings[:, borrower, asset]
                    - state.encumbered[:, borrower, asset]
                ).clamp_min(0.0)
                collateral_lending_capacity = (
                    free_collateral * price * (1.0 - haircut)
                )
                addition = torch.minimum(addition, collateral_lending_capacity)
            borrower_feature = A.REPO_BORROWING if repo else A.INTERBANK_BORROWING
            lender_feature = A.REVERSE_REPO_ASSETS if repo else A.INTERBANK_LOAN_ASSETS
            state.agent[:, lender, A.CASH] -= addition
            state.agent[:, borrower, A.CASH] += addition
            state.agent[:, borrower, borrower_feature] += addition
            state.agent[:, lender, lender_feature] += addition
            before = state.exposure[:, edge, E.VALUE]
            state.exposure[:, edge, E.VALUE] = before + addition
            state.exposure[:, edge, E.IS_ACTIVE] = torch.where(
                addition > EPS,
                torch.ones_like(state.exposure[:, edge, E.IS_ACTIVE]),
                state.exposure[:, edge, E.IS_ACTIVE],
            )
            state.exposure[:, edge, E.TICKS_TO_MATURITY] = torch.where(
                addition > EPS,
                state.exposure[:, edge, E.MATURITY_INTERVAL_TICKS],
                state.exposure[:, edge, E.TICKS_TO_MATURITY],
            )
            if repo:
                collateral_addition = (
                    addition / ((1.0 - haircut).clamp_min(0.05) * price)
                )
                state.exposure[:, edge, E.COLLATERAL_QUANTITY] += collateral_addition
                state.exposure[:, edge, E.COLLATERAL_VALUE] += (
                    collateral_addition * price
                )
                state.exposure[:, edge, E.HAIRCUT] = haircut
                state.encumbered[:, borrower, asset] += collateral_addition
            lender_available -= addition
    return state


def propagate_default_cascade(
    state: CUDAState, initial_defaults: torch.Tensor, max_rounds: int = 88,
    repo_liquidation_discount: float = 0.10,
    equity_buffer_sensitivity: torch.Tensor | float = 0.0,
    default_enabled: torch.Tensor | None = None,
    funding_default_eligible: torch.Tensor | None = None,
) -> CUDAState:
    """CPU-equivalent bounded default cascade with contractual recoveries."""
    pending = initial_defaults.clone()
    for _ in range(max_rounds):
        if not bool(pending.any()):
            break
        hit_matrix = (
            pending[:, state.borrower_index]
            & state.exposure[..., E.IS_ACTIVE].eq(1)
        )
        # as with rollover, synchronise once per cascade round rather than
        # once per network edge.  this preserves contractual ordering while
        # removing hundreds of serial gpu waits.
        hit_edge_tensor = torch.where(hit_matrix.any(dim=0))[0]
        hit_edges = hit_edge_tensor.tolist()
        hit_lenders = state.lender_index[hit_edge_tensor].tolist()
        hit_borrowers = state.borrower_index[hit_edge_tensor].tolist()
        hit_layers = state.exposure_type_index[hit_edge_tensor].tolist()
        hit_assets = state.collateral_asset_index[hit_edge_tensor].tolist()
        for edge, lender, borrower, layer, collateral_asset in zip(
            hit_edges,
            hit_lenders,
            hit_borrowers,
            hit_layers,
            hit_assets,
            strict=True,
        ):
            hit = hit_matrix[:, edge]
            exposure = torch.where(hit, state.exposure[:, edge, E.VALUE].clamp_min(0), 0.0)
            if layer == 0:
                asset = collateral_asset
                collateral = torch.minimum(
                    state.exposure[:, edge, E.COLLATERAL_QUANTITY].clamp_min(0),
                    state.holdings[:, borrower, asset].clamp_min(0),
                )
                price = state.asset[:, asset, J.PRICE].clamp_min(EPS)
                recovery = torch.minimum(
                    exposure,
                    collateral * price * (1.0 - repo_liquidation_discount),
                )
                # settle secured default in kind. the lender seizes collateral
                # worth the recovered amount; no fictitious external buyer or
                # external-cash constraint is required.
                transferred = torch.minimum(collateral, recovery / price)
                state.holdings[:, borrower, asset] -= transferred
                state.holdings[:, lender, asset] += transferred
                cash_recovery = torch.zeros_like(recovery)
                borrower_feature, lender_feature = A.REPO_BORROWING, A.REVERSE_REPO_ASSETS
            else:
                target = exposure * (1.0 - state.exposure[:, edge, E.LOSS_GIVEN_DEFAULT].clamp(0, 1))
                recovery = torch.minimum(target, state.agent[:, borrower, A.CASH].clamp_min(0))
                state.agent[:, borrower, A.CASH] -= recovery
                cash_recovery = recovery
                borrower_feature, lender_feature = A.INTERBANK_BORROWING, A.INTERBANK_LOAN_ASSETS
            loss = (exposure - recovery).clamp_min(0)
            state.agent[:, lender, lender_feature] = (state.agent[:, lender, lender_feature] - exposure).clamp_min(0)
            state.agent[:, borrower, borrower_feature] = (state.agent[:, borrower, borrower_feature] - exposure).clamp_min(0)
            state.agent[:, lender, A.CASH] += cash_recovery
            state.exposure[:, edge, E.CUMULATIVE_DEFAULT_LOSS] += loss
            state.exposure[:, edge, E.VALUE] = torch.where(hit, 0.0, state.exposure[:, edge, E.VALUE])
            state.exposure[:, edge, E.COLLATERAL_QUANTITY] = torch.where(hit, 0.0, state.exposure[:, edge, E.COLLATERAL_QUANTITY])
            state.exposure[:, edge, E.COLLATERAL_VALUE] = torch.where(hit, 0.0, state.exposure[:, edge, E.COLLATERAL_VALUE])
            state.exposure[:, edge, E.IS_ACTIVE] = torch.where(hit, 0.0, state.exposure[:, edge, E.IS_ACTIVE])
        state.encumbered.zero_()
        for asset in range(state.holdings.shape[2]):
            collateral = state.exposure[..., E.COLLATERAL_QUANTITY] * (state.collateral_asset_index == asset)[None] * (state.exposure_type_index == 0)[None] * (state.exposure[..., E.IS_ACTIVE] == 1)
            state.encumbered[..., asset].scatter_add_(1, state.borrower_index.expand(state.batch_size, -1), collateral)
        recompute_balance_sheets(state)
        compute_margin_calls(state)
        settle_margin_calls(state)
        recompute_balance_sheets(state)
        detect_constraint_breaches(state)
        pending = detect_defaults(
            state, include_margin=True,
            equity_buffer_sensitivity=equity_buffer_sensitivity,
            default_enabled=default_enabled,
            funding_default_eligible=funding_default_eligible,
        )
    return state


def apply_government_bailout_reentry(
    state: CUDAState,
    recovery_indicator: torch.Tensor,
    *,
    recapitalisation_ratio: torch.Tensor | float = 0.08,
    return_agent_mask: bool = False,
) -> torch.Tensor:
    """Resolve and recapitalise defaulted agents once the recovery regime begins."""
    recovery = recovery_indicator.to(state.agent.device).gt(0)
    defaulted = state.agent[..., A.DEFAULT_STATUS].eq(1)
    eligible = recovery[:, None] & defaulted
    assets = state.agent[..., A.TOTAL_ASSETS].clamp_min(EPS)
    ratio = torch.as_tensor(
        recapitalisation_ratio, dtype=state.agent.dtype, device=state.agent.device
    )
    if ratio.ndim == 0:
        required_equity = assets * ratio
    else:
        required_equity = assets * ratio[:, None]
    injection = (required_equity - state.agent[..., A.EQUITY]).clamp_min(0.0)
    injection = torch.where(eligible, injection, torch.zeros_like(injection))
    state.agent[..., A.CASH] += injection
    state.agent[..., A.EQUITY] += injection
    state.agent[..., A.DEFAULT_STATUS] = torch.where(
        eligible, torch.zeros_like(state.agent[..., A.DEFAULT_STATUS]),
        state.agent[..., A.DEFAULT_STATUS],
    )
    state.agent[..., A.ORDINARY_TRADING_ELIGIBLE] = torch.where(
        eligible, torch.ones_like(state.agent[..., A.ORDINARY_TRADING_ELIGIBLE]),
        state.agent[..., A.ORDINARY_TRADING_ELIGIBLE],
    )
    for feature in (
        A.FUNDING_SHORTFALL, A.UNPAID_MARGIN_CALL, A.UNPAID_FUNDING_COST,
        A.MARGIN_CALL_DUE, A.BREACH_LEVERAGE, A.BREACH_CASH,
        A.BREACH_MARGIN, A.BREACH_TOTAL,
    ):
        state.agent[..., feature] = torch.where(
            eligible, torch.zeros_like(state.agent[..., feature]),
            state.agent[..., feature],
        )
    recompute_balance_sheets(state)
    return eligible if return_agent_mask else eligible.to(torch.float64).sum(1)
