import numpy as np
import pandas as pd
import pytest

from nowcast import engine
from nowcast.config import load_config
from nowcast.demo import make_store

DEC, NOV = pd.Timestamp("2026-12-01"), pd.Timestamp("2026-11-01")


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["simulation"]["draws"] = 2000
    c["dfm"]["em_iters"] = 25
    return c


@pytest.fixture(scope="module")
def fitted(cfg):
    return engine.run_dfm(make_store("2026-12-14"), cfg, "2026-12-14")


def test_targets(fitted):
    res, _ = fitted
    assert set(res.draws["cpi"]) == {DEC}
    assert set(res.draws["pce"]) == {NOV, DEC}
    assert set(res.draws["pce_core"]) == {NOV, DEC}
    assert set(res.draws["cpi_gas_sa"]) == {DEC}


def test_pump_block_recovers_structure(fitted):
    m = fitted[0].models["dfm"]
    # synthetic pump = margin + EWMA(RBOB): log elasticity ~ RBOB/pump ~ 0.67
    assert m["retail_gas"]["coef"]["s"] == pytest.approx(0.67, abs=0.05)
    # synthetic gas CPI = 1.05 x change in monthly pump average
    assert m["cpi_gas_sa"]["coef"]["dM"] == pytest.approx(1.05, abs=0.1)
    assert m["cpi_gas_sa"]["coef"]["dG"] == pytest.approx(0.7, abs=0.1)
    assert m["cpi_gas_sa"]["coef"]["seas"] == pytest.approx(-1.0, abs=0.05)


def test_joint_draws_are_correlated(fitted):
    d = fitted[0].draws
    assert np.corrcoef(d["cpi_core"][DEC], d["pce_core"][DEC])[0, 1] > 0.3
    assert np.corrcoef(d["cpi_core"][DEC], d["cpi"][DEC])[0, 1] > 0.5


def test_published_core_cpi_tightens_core_pce(fitted):
    d = fitted[0].draws
    assert d["pce_core"][NOV].std() < d["pce_core"][DEC].std()


def test_override_enters_as_observation(cfg, fitted):
    _, params = fitted
    base = 100 * np.expm1(fitted[0].draws["pce_core"][DEC]).mean()
    c = {**cfg, "overrides": {"core_cpi": {"2026-12": {"mean": 0.8}}}}
    res, _ = engine.run_dfm(make_store("2026-12-14"), c, "2026-12-14", params=params, em_iters=0)
    core = 100 * np.expm1(res.draws["cpi_core"][DEC])
    assert core.mean() == pytest.approx(0.8, abs=0.03)
    # a hot core CPI pin pulls core PCE and headline CPI up through the shared states
    assert 100 * np.expm1(res.draws["pce_core"][DEC]).mean() > base + 0.1


def test_gas_band_narrows_through_month(cfg, fitted):
    _, params = fitted
    early, _ = engine.run_dfm(make_store("2026-12-02"), cfg, "2026-12-02", params=params, em_iters=0)
    late, _ = engine.run_dfm(make_store("2026-12-30"), cfg, "2026-12-30", params=params, em_iters=0)
    assert late.draws["cpi_gas_sa"][DEC].std() < 0.6 * early.draws["cpi_gas_sa"][DEC].std()


def test_lagged_indicator_from_shared_series(cfg):
    """A monthly series used twice at different lags (as Manheim is) builds two
    indicators, neither of which becomes a forecast target."""
    from nowcast.models.dfm import MixedFreqDFM
    store = make_store("2026-12-14")
    core = store["cpi_core"]
    store.series["manheim"] = core.shift(-1).dropna()  # leads core by a month
    c = {**cfg, "dfm": {**cfg["dfm"], "use_blocks": ["lseg_used_cars"]}}
    m = MixedFreqDFM(store, DEC, start="2015-01-01", cfg=c)
    names = {sp.name for sp in m.specs if sp.indicator}
    assert names == {"manheim_l1", "manheim_l2"}
    # lag 1: Manheim for Nov is information about Dec
    x = engine.indicator_series(store["manheim"], "manheim_l1", c)
    assert x.index.max() == store["manheim"].index.max() + pd.DateOffset(months=1)
