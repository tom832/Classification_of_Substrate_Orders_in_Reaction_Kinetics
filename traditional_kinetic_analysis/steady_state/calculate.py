"""Reproduce the regressions in Figure S6 (catalyst order) and Figure 5f (Hammett)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "Bures_model_prediction" / "Data" / "all_data.csv"
SUBSTRATES = ["1a", "1b", "1d", "1e", "1f", "1g"]
SIGMA_PLUS = [-0.07, 0.0, -0.28, -0.78, 0.11, 0.49]
TESTS = ["test_1", "test_2", "test_3"]


def rate(time, concentration):
    """Magnitude of the consumption slope in the inclusive SI Section 5.2 window."""
    keep = (concentration >= 0.072) & (concentration <= 0.108)
    return -linregress(time[keep], concentration[keep]).slope


def loading_series():
    # Each four-column block starts with metadata followed by three concentration traces.
    raw = pd.read_csv(RAW, header=None, float_precision="round_trip")
    rows = []
    for start in range(0, 20, 4):
        substrate = float(raw.iloc[0, start].removeprefix("SubstrateInitConc").removesuffix(" M"))
        catalyst = float(raw.iloc[1, start].removeprefix("CatConc").removesuffix(" M"))
        rates = []
        for col in range(start + 1, start + 4):
            y = raw[col].dropna()
            rates.append(rate(y.index.to_numpy(), y.to_numpy()))
        rows.append([100 * catalyst / substrate, *rates])
    df = pd.DataFrame(rows, columns=["Cu_mol_pct", *TESTS])
    df["mean_rate"] = df[TESTS].mean(axis=1)
    df["log10_Cu_fraction"] = np.log10(df.Cu_mol_pct / 100)
    df["log10_mean_rate"] = np.log10(df.mean_rate)
    df["sd_log10_rates"] = np.log10(df[TESTS]).std(axis=1, ddof=1)
    return df


def hammett_series(loading):
    points = pd.read_csv(HERE / "S8_fit_points.csv", float_precision="round_trip")
    groups = points.groupby(["panel", "replicate"])
    # Figure S5b supplies the three 1a rates, with no extra copy of those data.
    row, = loading.loc[np.isclose(loading.Cu_mol_pct, 1), TESTS].to_numpy()
    rates = [row]
    for panel in ["S8a", "S8b", "S8c", "S8d", "S8e"]:
        reps = []
        for rep in (1, 2, 3):
            group = groups.get_group((panel, rep))
            reps.append(rate(group.time_min.to_numpy(), group.concentration_M.to_numpy()))
        rates.append(reps)
    df = pd.DataFrame(rates, columns=TESTS)
    df.insert(0, "substrate", SUBSTRATES)
    df["mean_rate"] = df[TESTS].mean(axis=1)
    df["sigma_p_plus"] = SIGMA_PLUS
    reference = df.loc[df.substrate == "1b", "mean_rate"].item()
    df["log10_rate_ratio"] = np.log10(df.mean_rate / reference)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "rerun")
    args = parser.parse_args()
    loading = loading_series()
    hammett = hammett_series(loading)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data, x, y in [
        ("S5", loading, "log10_Cu_fraction", "log10_mean_rate"),
        ("S6", hammett, "sigma_p_plus", "log10_rate_ratio"),
    ]:
        fit = linregress(data[x], data[y])
        print(f"{name}  slope {fit.slope:.6f}  intercept {fit.intercept:.6f}  R2 {fit.rvalue**2:.6f}")
        data.to_csv(args.out / f"Table_{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
