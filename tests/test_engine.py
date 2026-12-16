import numpy as np
import pandas as pd
import pytest

from nowcast import engine
from nowcast.config import load_config
from nowcast.demo import make_store


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["simulation"]["draws"] = 1000
    return c


@pytest.fixture(scope="module")
def result(cfg):
    return engine.run(make_store("2026-12-14"), cfg, "2026-12-14")


def test_targets_cover_unpublished_months(result):
    dec, nov = pd.Timestamp("2026-12-01"), pd.Timestamp("2026-11-01")
    assert set(result.draws["cpi"]) == {dec}            # Nov CPI already out
    assert set(result.draws["pce"]) == {nov, dec}       # Nov PCE still pending
    assert set(result.draws["pce_core"]) == {nov, dec}


def test_bridges_recover_synthetic_structure(result):
    m = result.models
    assert m["gasoline"]["bridge_slope"] == pytest.approx(1.05, abs=0.1)
    assert m["gasoline"]["passthrough_k"] == pytest.approx(1.0, abs=0.15)
    # headline is a relative-importance identity; synthetic weights (80/13.5/6.5)
    # are close to BLS's, so the identity residual is small
    assert m["cpi"]["resid_sd_bp"] < 5
    # the S&P channel into core PCE is off by default (BEA 2026 method change)
    assert not any(k.startswith("spx") for k in m["pce_core"]["coef"])


def test_spx_channel_can_be_switched_back_on(cfg):
    c = {**cfg, "spx_in_core_pce": True}
    r = engine.run(make_store("2026-12-14"), c, "2026-12-14")
    assert r.models["pce_core"]["coef"]["spx_l0"] == pytest.approx(0.04, abs=0.02)


def test_missing_month_is_not_a_one_month_change():
    s = pd.Series([100.0, 101.0, 103.0], index=pd.to_datetime(["2025-09-01", "2025-11-01", "2025-12-01"]))
    d = engine.monthly_log_change(s)
    assert list(d.index) == [pd.Timestamp("2025-12-01")]  # Nov (a 2-month change) dropped
    cfg = {"data_breaks": [{"months": ["2025-12-01"], "series": ["x"]}]}
    assert engine.monthly_log_change(s, "x", cfg).empty


def test_known_cpi_feeds_pce_bridge_without_cpi_noise(result):
    # Nov PCE uses published Nov core CPI, so it is tighter than Dec PCE.
    nov, dec = pd.Timestamp("2026-11-01"), pd.Timestamp("2026-12-01")
    assert result.draws["pce_core"][nov].std() < result.draws["pce_core"][dec].std()


def test_gas_uncertainty_shrinks_through_month(cfg):
    early = engine.run(make_store("2026-12-02"), cfg, "2026-12-02")
    late = engine.run(make_store("2026-12-30"), cfg, "2026-12-30")
    m = pd.Timestamp("2026-12-01")
    assert late.draws["cpi_gas_sa"][m].std() < early.draws["cpi_gas_sa"][m].std()


def test_print_probs_sum_to_one(result):
    p = result.print_probs("cpi_core", pd.Timestamp("2026-12-01"), min_p=0)
    assert sum(p.values()) == pytest.approx(1.0)


def test_yoy_matches_chain(result):
    t = result.table()
    row = t[(t.measure == "CPI") & (t.month == "2026-12")].iloc[0]
    lev = result.levels["cpi"]
    implied = 100 * (lev.iloc[-1] * np.exp(result.draws["cpi"][pd.Timestamp("2026-12-01")]).mean()
                     / lev[pd.Timestamp("2025-12-01")] - 1)
    assert row.yoy == pytest.approx(implied, abs=0.01)


def test_override_pins_mean(cfg):
    c = {**cfg, "overrides": {"core_cpi": {"2026-12": {"mean": 0.25}}}}
    r = engine.run(make_store("2026-12-14"), c, "2026-12-14")
    mm = 100 * np.expm1(r.draws["cpi_core"][pd.Timestamp("2026-12-01")])
    assert mm.mean() == pytest.approx(0.25, abs=0.01)


def test_asof_masks_unreleased(cfg):
    store = make_store("2026-12-14").asof("2026-12-05", cfg["release_lag_days"])
    assert store["cpi"].index.max() == pd.Timestamp("2026-10-01")
    assert store["rbob"].index.max() <= pd.Timestamp("2026-12-05")


def test_indicator_series_transforms():
    import numpy as np
    import pandas as pd
    from nowcast.engine import indicator_series
    cfg = {"series": {"x": {"freq": "M"}, "lv": {"freq": "M"}, "d": {"freq": "D"}, "ns": {"freq": "M", "nsa": True}},
           "dfm": {"indicators": {"lv": {"transform": "level"}, "d": {"transform": "logdiff"}}}}
    idx = pd.date_range("2020-01-01", periods=60, freq="MS")
    x = pd.Series(100 * 1.01 ** np.arange(60), index=idx)
    assert np.allclose(indicator_series(x, "x", cfg), 100 * np.log(1.01))
    assert indicator_series(x, "lv", cfg).equals(x)
    # daily: complete-month averages only
    days = pd.bdate_range("2024-01-01", "2024-03-15")
    dd = pd.Series(np.exp(np.arange(len(days)) * 0.001), index=days)
    out = indicator_series(dd, "d", cfg)
    assert out.index.max() == pd.Timestamp("2024-02-01")
    # NSA: month-of-year pattern removed
    seas = pd.Series(np.where(idx.month == 7, 1.05, 1.0), index=idx).cumprod() * 100
    ns = indicator_series(seas, "ns", cfg)
    assert ns.std() < 1e-6


def test_market_compare_print_probabilities():
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from nowcast import market
    m = pd.Timestamp("2026-12-01")
    x = np.array([0.2] * 30 + [0.3] * 50 + [0.4] * 20) / 100  # m/m in decimal
    res = SimpleNamespace(draws={"cpi_core": {m: np.log1p(x)}})
    cons = market.consensus({"consensus": {"core_cpi": {"2026-12": 0.3}}}, None)
    t = market.compare(res, cons)
    r = t.iloc[0]
    assert (r.p_below, r.p_equal, r.p_above) == (0.3, 0.5, 0.2)


def test_clevelandfed_parse():
    from nowcast.data import clevelandfed as cf
    raw = [{"chart": {"subcaption": "2026-12"},
            "categories": [{"category": [{"label": "12/30"}, {"label": "CPI Nov", "vline": "true"},
                                         {"label": "01/02"}]}],
            "dataset": [{"seriesname": "Core CPI Inflation", "data": [
                {"value": "0.25", "tooltext": "Core CPI{br}12/30{br}0.25{br}"},
                {"value": "0.27", "tooltext": "Core CPI{br}01/02{br}0.27{br}"}]},
                {"seriesname": "Actual Core CPI Inflation", "data": [
                    {"value": "", "tooltext": "Actual Core CPI Inflation{br}12/30{br}{br}"}]}]}]
    df = cf.parse(raw)
    assert list(df.date.dt.year) == [2026, 2027]  # window crosses year end
    a = cf.asof(df, "2026-12-31")
    assert a.loc[(pd.Timestamp("2026-12-01"), "cpi_core"), "value"] == 0.25


def test_manheim_parse():
    import io
    import pandas as pd
    from nowcast.data import manheim
    df = pd.DataFrame({"": pd.to_datetime(["2026-10-01", "2026-11-01"]),
                       "Index (1/97 = 100)": [206.8, 207.0], "SA Price % MoM": [0.0047, 0.0007]})
    buf = io.BytesIO()
    df.to_excel(buf, sheet_name="DATA", index=False)
    s = manheim.parse(buf.getvalue())
    assert s.loc["2026-11-01"] == 207.0 and len(s) == 2


def test_bridge_fits_first_release_target():
    import numpy as np
    import pandas as pd
    from nowcast.models.bridge import Bridge
    idx = pd.date_range("2010-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(0)
    x = pd.Series(rng.standard_normal(60), index=idx)
    hist = {"y": x * 0 + 1.0, "y__first": 2 * x.shift(1), "x": x}
    b = Bridge("y", [("x", 1)]).fit(hist)
    assert abs(b.beta[1] - 2) < 1e-6  # fit on the first-release target, not the latest


def test_first_release_wanted():
    from nowcast.data.store import first_release_wanted
    cfg = {"fit_first_release": ["cpi", "core_rest"]}
    assert first_release_wanted("cpi_core", cfg) and first_release_wanted("core_rest", cfg)
    assert not first_release_wanted("pce_core", cfg)
    assert not first_release_wanted("cpi", {"fit_first_release": False})


def test_bls_parse():
    from nowcast.data.bls import parse
    p = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [
        {"year": "2025", "period": "M11", "value": "10.5"},
        {"year": "2025", "period": "M10", "value": "-"},
        {"year": "2025", "period": "M13", "value": "9"},
        {"year": "2025", "period": "M09", "value": "10.0"}]}]}}
    s = parse(p)
    assert list(s.index.month) == [9, 11] and s.iloc[-1] == 10.5
