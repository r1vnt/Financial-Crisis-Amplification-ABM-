"""GPU-side invariant checks; no per-agent history is retained."""

import torch
from .schema import AgentFeature as A, AssetFeature as J, ExposureFeature as E
from .state import CUDAState


def check_invariants(state: CUDAState, atol: float = 1e-8, rtol: float = 1e-10) -> dict[str, torch.Tensor]:
    residual = (state.agent[..., A.TOTAL_ASSETS] - state.agent[..., A.LIABILITIES] - state.agent[..., A.EQUITY]).abs()
    accounting = (residual <= atol + rtol * state.agent[..., A.TOTAL_ASSETS].abs().clamp_min(1)).all(1)
    finite = torch.isfinite(state.agent).all((1, 2)) & torch.isfinite(state.asset).all((1, 2)) & torch.isfinite(state.exposure).all((1, 2))
    nonnegative = (state.agent[..., A.CASH] >= -atol).all(1) & (state.agent[..., A.LIABILITIES] >= -atol).all(1) & (state.holdings >= -atol).all((1, 2)) & (state.asset[..., J.EXTERNAL_CASH] >= -atol).all(1)
    collateral = ((state.encumbered >= -atol) & (state.encumbered <= state.holdings + atol)).all((1, 2))
    quantities = state.holdings.sum(1) + state.asset[..., J.EXTERNAL_INVENTORY] + state.asset[..., J.STABILISING_INVENTORY]
    conservation = torch.isclose(quantities, state.asset[..., J.OUTSTANDING_QUANTITY], atol=atol, rtol=rtol).all(1)
    exposure = (state.exposure[..., E.VALUE] >= -atol).all(1)
    for layer, borrower_feature, lender_feature in ((0, A.REPO_BORROWING, A.REVERSE_REPO_ASSETS), (1, A.INTERBANK_BORROWING, A.INTERBANK_LOAN_ASSETS)):
        value = state.exposure[..., E.VALUE] * (state.exposure_type_index == layer)[None] * (state.exposure[..., E.IS_ACTIVE] == 1)
        borrower = torch.zeros_like(state.agent[..., A.CASH])
        lender = torch.zeros_like(borrower)
        borrower.scatter_add_(1, state.borrower_index.expand(state.batch_size, -1), value)
        lender.scatter_add_(1, state.lender_index.expand(state.batch_size, -1), value)
        exposure &= torch.isclose(borrower, state.agent[..., borrower_feature], atol=atol, rtol=rtol).all(1)
        exposure &= torch.isclose(lender, state.agent[..., lender_feature], atol=atol, rtol=rtol).all(1)
    checks = {"accounting": accounting, "finite": finite, "nonnegative": nonnegative, "collateral": collateral, "quantity_conservation": conservation, "exposure": exposure}
    valid = torch.stack(list(checks.values())).all(0)
    state.failed |= ~valid
    state.violation_count += (~torch.stack(list(checks.values()))).sum(0)
    return checks
