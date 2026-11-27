from __future__ import annotations

import pytest

from pysharpe.config import ExecutionConfig
from pysharpe.execution.allocator import AllocationConfig


def test_execution_config_validation():
    with pytest.raises(ValueError, match="dividend_yield_estimate must be between"):
        ExecutionConfig(dividend_yield_estimate=-0.1)

    with pytest.raises(ValueError, match="withholding_tax_rate must be between"):
        ExecutionConfig(withholding_tax_rate=1.5)

    with pytest.raises(ValueError, match="fx_fee_bps cannot be negative"):
        ExecutionConfig(fx_fee_bps=-50.0)


def test_allocation_config_validation():
    with pytest.raises(ValueError, match="Allocation weights cannot be negative"):
        AllocationConfig(weight_underweight=-0.5)

    with pytest.raises(ValueError, match="min_allocation_dollars cannot be negative"):
        AllocationConfig(min_allocation_dollars=-10.0)
