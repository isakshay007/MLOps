import numpy as np
import pandas as pd
import pytest

import air_quality as aq


def test_table_shape(table):
    # 42 neighbourhoods x 2 seasons x 12 years
    assert len(table) == 1008
    assert table["area_id"].nunique() == 42
    assert sorted(table["year"].unique()) == list(range(2009, 2021))
    assert table[["no2", "pm25"]].notna().all().all()
    assert set(table["borough"]) == set(aq.BOROUGHS.values())


def test_winter_counts_towards_later_year(table):
    # "Winter 2008-09" starts in Dec 2008 and belongs to 2009; there is no 2008 row
    assert table["year"].min() == 2009
    assert (table[table["year"] == 2009]["season"].value_counts() == 42).all()


def test_encode_has_fixed_columns(table):
    one_year = aq.encode(table[table["year"] == 2015])
    one_row = aq.encode(table.head(1))
    assert list(one_year.columns) == list(one_row.columns)
    assert one_row.shape[1] == 1 + 2 + 5  # no2 + 2 seasons + 5 boroughs


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    data = rng.normal(10, 2, 500)
    assert aq.psi(data, data) == pytest.approx(0, abs=1e-9)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    reference, shifted = rng.normal(10, 2, 500), rng.normal(13, 2, 500)
    assert aq.psi(reference, shifted) >= aq.PSI_MAJOR


@pytest.mark.parametrize("value, level", [(0.0, "none"), (0.099, "none"), (0.1, "moderate"),
                                          (0.249, "moderate"), (0.25, "major"), (3.0, "major")])
def test_drift_level_thresholds(value, level):
    assert aq.drift_level(value) == level


def test_check_drift_fields(table):
    result = aq.check_drift(table[table["year"] <= 2011], table[table["year"] == 2020], "pm25")
    assert result["feature"] == "pm25"
    assert result["drift_level"] == "major"
    assert result["ks_pvalue"] < 0.05
    assert result["current_mean"] < result["reference_mean"]  # PM2.5 fell
    assert result["mean_change_pct"] < -30


def test_no_drift_within_training_years(table):
    baseline = table[table["year"] <= 2011]
    assert aq.check_drift(baseline, baseline, "no2")["drift_level"] == "none"


def test_train_and_evaluate(table):
    model, info = aq.train(table, [2009, 2010, 2011])
    assert info == {"train_years": [2009, 2010, 2011], "rows": 252, "cv_mae": info["cv_mae"]}
    assert 0 < info["cv_mae"] < 1.5
    metrics = aq.evaluate(model, table[table["year"] == 2010])
    assert set(metrics) == {"rows", "mae", "rmse", "r2", "bias"}
    assert metrics["r2"] > 0.5


def test_error_grows_with_drift(table):
    model, _ = aq.train(table, [2009, 2010, 2011])
    early = aq.evaluate(model, table[table["year"] == 2012])["mae"]
    late = aq.evaluate(model, table[table["year"] == 2020])["mae"]
    assert late > 2 * early
    # The model over-predicts once pollution has fallen
    assert aq.evaluate(model, table[table["year"] == 2020])["bias"] > 0


def test_load_table_ignores_other_rows(tmp_path):
    rows = pd.read_csv(aq.RAW_CSV)
    subset = rows[(rows["Geo Type Name"] == "Borough") | (rows["Name"] == "Ozone (O3)")]
    path = tmp_path / "subset.csv"
    subset.to_csv(path, index=False)
    with pytest.raises(ValueError, match="No seasonal UHF42 PM2.5/NO2 rows"):
        aq.load_table(path)
