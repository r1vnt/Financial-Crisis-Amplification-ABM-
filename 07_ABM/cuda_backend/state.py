"""Batched CUDA state container."""

from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass
class CUDAState:
    agent: torch.Tensor          # [batch, agent, feature]
    asset: torch.Tensor          # [batch, asset, feature]
    holdings: torch.Tensor       # [batch, agent, asset]
    encumbered: torch.Tensor     # [batch, agent, asset]
    exposure: torch.Tensor       # [batch, edge, feature]
    lender_index: torch.Tensor   # [edge]
    borrower_index: torch.Tensor # [edge]
    collateral_asset_index: torch.Tensor
    exposure_type_index: torch.Tensor
    liquidity_strategy: torch.Tensor
    conservative_strategy: torch.Tensor
    risk_tolerance: torch.Tensor
    liquidation_sensitivity: torch.Tensor
    target_weights: torch.Tensor
    liquidity_provider: torch.Tensor
    price_absorption: torch.Tensor
    priority_order: torch.Tensor
    failed: torch.Tensor         # [batch] bool
    violation_count: torch.Tensor

    @classmethod
    def from_compiled(cls, compiled: dict, *, batch_size: int = 1, device: str | torch.device = "cuda") -> "CUDAState":
        dev = torch.device(device)
        expand = lambda x: x.to(dev).expand(batch_size, *x.shape[1:]).clone()
        return cls(
            agent=expand(compiled["agent"]), asset=expand(compiled["asset"]),
            holdings=expand(compiled["holdings"]), encumbered=expand(compiled["encumbered"]),
            exposure=expand(compiled["exposure"]),
            lender_index=compiled["lender_index"].to(dev),
            borrower_index=compiled["borrower_index"].to(dev),
            collateral_asset_index=compiled["collateral_asset_index"].to(dev),
            exposure_type_index=compiled["exposure_type_index"].to(dev),
            liquidity_strategy=compiled["liquidity_strategy"].to(dev),
            conservative_strategy=compiled["conservative_strategy"].to(dev),
            risk_tolerance=compiled["risk_tolerance"].to(dev),
            liquidation_sensitivity=compiled["liquidation_sensitivity"].to(dev),
            target_weights=compiled["target_weights"].to(dev),
            liquidity_provider=compiled["liquidity_provider"].to(dev),
            price_absorption=compiled["price_absorption"].to(dev),
            priority_order=compiled["priority_order"].to(dev),
            failed=torch.zeros(batch_size, dtype=torch.bool, device=dev),
            violation_count=torch.zeros(batch_size, dtype=torch.int64, device=dev),
        )

    @property
    def batch_size(self) -> int:
        return self.agent.shape[0]
