from pathlib import Path

import pandas as pd
import pytest

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "products_sample.parquet"


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE)
