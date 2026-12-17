"""Five-class permutation importance for SI Table S2 (AutoGluon 1.1.1)."""
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

MODEL = Path("AutogluonModels/5_class/tsfresh_raw_feat__s__best_quality__3.0h")
RESULT = Path("feature_importance_5class_5000rows_5shuffles.csv")
SHUFFLES = 5


def load_test_data(folder=Path("data/5_class")):
    """Keep the feature table's row order and match all 5,000 test trajectories."""
    features = pd.read_csv(folder / "test_tsfresh_feat.csv", usecols=lambda c: not c.startswith("p"))
    raw = pd.read_csv(folder / "test.csv", usecols=lambda c: not c.startswith("p"))
    data = features.merge(raw, on=["id", "class"], validate="one_to_one")
    if len(data) != 5000 or len(features) != len(data) or len(raw) != len(data) or not data.id.is_unique:
        raise ValueError("Expected 5,000 unique matching test IDs and labels for Table S2")
    return data.replace([np.inf, -np.inf], np.nan)


def compute_importance(predictor, data, *, features=None):
    """Use the full test set and the number of repeats in the archived estimates."""
    result = predictor.feature_importance(
        data=data, features=features, subsample_size=len(data), num_shuffle_sets=SHUFFLES
    )
    if result.empty or not result["n"].eq(SHUFFLES).all():
        raise RuntimeError("Incomplete feature importance calculation")
    return result


if __name__ == "__main__":
    test_data = load_test_data()
    model = TabularPredictor.load(str(MODEL))
    compute_importance(model, test_data).to_csv(RESULT.with_suffix(".rerun.csv"))
