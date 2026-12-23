# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters module, landslides and earthquakes: the rules, the checks, and end to end on the synthetic hills."""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from sarcompare.disaster import terrain as T
from sarcompare.disaster.landslide import keep_patches, no_event_share, scar_cells, split_dates
from sarcompare.disaster.quake import QuakeEvent, area_around, choose_pairs, parse_usgs, rupture_km
from sarcompare.products import Product


# ---------------------------------------------------------------------- terrain
def test_dem_tiles_and_slope():
    assert T.dem_tiles((76.05, 11.47, 76.17, 11.57)) == ["N11_00_E076"]
    assert T.dem_tiles((-0.5, -0.5, 0.5, 0.5)) == ["S01_00_W001", "S01_00_E000", "N00_00_W001", "N00_00_E000"]
    assert "Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif" in T.dem_urls((76.1, 11.5, 76.2, 11.6))[0]
    x = np.arange(50) * 40.0
    dem = np.tile(x * np.tan(np.radians(30)), (40, 1))  # a plane rising 30° to the east
    assert np.allclose(T.slope_deg(dem, 40.0)[5:-5, 5:-5], 30, atol=0.01)
    assert 0 <= T.hillshade(dem, 40.0).min() <= T.hillshade(dem, 40.0).max() <= 1


# ---------------------------------------------------------------------- landslide rules
def test_split_dates_skips_the_event_day():
    d = [date(2026, 6, 1 + 6 * k) for k in range(5)]  # 1, 7, 13, 19, 25 June
    assert split_dates(d, date(2026, 6, 13), 4, 4) == ([0, 1], [3, 4])
    assert split_dates(d, date(2026, 6, 10), 1, 1) == ([1], [2])
    assert split_dates(d, date(2026, 6, 10), 1, 2, after_pick="latest") == ([1], [3, 4])


def test_scar_rule_and_no_event_check():
    rng = np.random.default_rng(3)
    cube = -11 + rng.normal(0, 0.5, (6, 60, 60))
    cube[3:, 20:30, 20:30] = -20 + rng.normal(0, 0.5, (3, 10, 10))  # a slope fails after the 3rd image
    eligible = np.ones((60, 60), bool)
    flag, drop = scar_cells(cube, [0, 1, 2], [3, 4, 5], eligible, 3.0, 2.0)
    kept = keep_patches(flag, 6)
    assert kept[20:30, 20:30].all() and kept.sum() == 100
    assert np.nanmedian(drop[20:30, 20:30]) == pytest.approx(9, abs=0.6)
    assert not scar_cells(cube, [0, 1, 2], [3, 4, 5], ~eligible, 3.0, 2.0)[0].any()  # only eligible cells
    share, n = no_event_share(cube, [0, 1, 2], [3, 4, 5], eligible, 3.0, 2.0, 6)
    assert n == 4 and share == 0  # no change within either side
    cube[1:3, 40:50, 40:50] -= 8  # a field cut between the 1st and 2nd image: a false alarm the check must see
    share, _ = no_event_share(cube, [0, 1, 2], [3, 4, 5], eligible, 3.0, 2.0, 6)
    assert share > 0


# ---------------------------------------------------------------------- earthquake helpers
USGS = {"features": [
    {"id": "us7000abcd", "properties": {"mag": 5.6, "place": "12 km N of Somewhere, Nepal", "time": 1784000000000,
                                        "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us7000abcd"},
     "geometry": {"coordinates": [85.3, 27.7, 15.0]}},
    {"id": "bad", "properties": {"mag": None, "time": 0}, "geometry": {"coordinates": [0, 0, 0]}},
]}


def test_usgs_parsing_and_event_round_trip():
    evs = parse_usgs(USGS)
    assert len(evs) == 1 and evs[0].magnitude == 5.6 and evs[0].lat == 27.7 and evs[0].depth_km == 15
    assert evs[0].time.tzinfo is not None and "M5.6" in evs[0].label()
    back = QuakeEvent.from_dict(json.loads(json.dumps(evs[0].to_dict())))
    assert back == evs[0]
    manual = QuakeEvent.from_dict({"time": "2026-08-01", "lat": 30.0, "lon": 79.0, "magnitude": 6.0})
    assert manual.date == date(2026, 8, 1) and manual.depth_km == 10


def test_area_from_magnitude():
    assert rupture_km(6.0) == pytest.approx(12.6, abs=0.1) and rupture_km(7.0) == pytest.approx(49.0, abs=0.2)
    ev = QuakeEvent("x", datetime(2026, 8, 1, tzinfo=timezone.utc), 30.0, 79.0, 10, 5.0)
    w, s, e, n = area_around(ev)
    assert (n - s) * 111.32 == pytest.approx(20, abs=0.1)  # small quakes: at least 10 km each way
    w, s, e, n = area_around(QuakeEvent("y", ev.time, 30.0, 79.0, 10, 7.8), max_half_km=25)
    assert (n - s) * 111.32 == pytest.approx(50, abs=0.1)


def test_choose_pairs():
    def p(d1, d2, track=65):
        return Product("NISAR", "GUNW", f"{d1}_{d2}", date1=d1, date2=d2, flight_direction="DESCENDING", track=track)

    ev = date(2026, 7, 30)
    prods = [p(date(2026, 7, 8), date(2026, 7, 20)), p(date(2026, 7, 20), date(2026, 8, 1)),
             p(date(2026, 7, 8), date(2026, 8, 1)), p(date(2026, 8, 1), date(2026, 8, 13)),
             p(date(2026, 7, 26), date(2026, 8, 7), track=12)]
    co, pre = choose_pairs(prods, ev)
    assert co.date1 == date(2026, 7, 20) and co.date2 == date(2026, 8, 1) and co.track == 65
    assert pre.date2 == date(2026, 7, 20)
    assert choose_pairs([prods[0], prods[3]], ev) == (None, None)


# ---------------------------------------------------------------------- end to end on the synthetic hills
@pytest.fixture(scope="module")
def ls_run(tmp_path_factory):
    from sarcompare.disaster.demo import landslide_demo_config
    from sarcompare.disaster.landslide import LandslidePipeline

    root = tmp_path_factory.mktemp("ls")
    return LandslidePipeline(landslide_demo_config(root / "data", str(root / "out"))).run()


def test_landslide_demo_finds_the_scars_not_the_clearing(ls_run):
    r, st = ls_run, ls_run.stats
    assert st["n_scars"] == 3 and st["n_before"] == 4 and st["n_after"] == 3
    assert 20 <= st["scar_ha"] <= 35  # the slides cover ~33 ha, of which ~27 ha on slopes over 15°
    assert st["signal_ratio"] > 3  # the cleared patch shows up only in the no-event check
    assert {z.label for z in r.zones} == {"clear"} and r.zones[0].area_ha > r.zones[-1].area_ha
    # the steep pasture dries out after the rains and drops as much as a scar would, but grass slopes are not checked
    from sarcompare.disaster.demo import LS_CRS, LS_PASTURE, HillScene

    scene = HillScene.for_bbox()
    X, Y = np.meshgrid(r.grid.x, r.grid.y)
    pasture = np.hypot(X - scene.cx - LS_PASTURE[0], Y - scene.cy - LS_PASTURE[1]) < LS_PASTURE[2] - 80
    assert str(r.grid.crs) == LS_CRS
    assert np.nanmedian(r.drop[pasture]) > 4 and np.nanmedian(r.slope[pasture]) > 20
    assert not r.eligible[pasture].any() and not r.scars[pasture].any() and st["not_checked_km2"] > 0.3
    assert any(z.people_near > 0 for z in r.zones)  # one scar is next to a village
    out = Path(r.outputs["report"]).parent
    for f in ("landslide_scars.tif", "hv_drop_db.tif", "landslide_scars.geojson", "metrics.json", "report.html",
              "figures/maps.png", "figures/check.png"):
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    assert m["config"]["event_date"] == "2026-07-30" and "earthdata_token" not in m["config"]
    gj = json.loads((out / "landslide_scars.geojson").read_text())
    assert len(gj["features"]) == 3
    html = (out / "report.html").read_text()
    assert "Synthetic demo data" in html and "Copernicus DEM" in html


def test_quake_demo(tmp_path):
    from sarcompare.disaster.demo import quake_demo_config
    from sarcompare.disaster.quake import QuakePipeline

    r = QuakePipeline(quake_demo_config(tmp_path / "data", str(tmp_path / "out"))).run()
    st = r.stats
    assert r.co_pair["date1"] == "2026-07-20" and r.co_pair["date2"] == "2026-08-01"  # shortest pair across
    assert r.pre_pair["date2"] == "2026-07-20"
    assert 14 <= st["los_toward_cm"] <= 22 and st["moved_5cm_km2"] > 20
    assert 9 <= st["damage_ha"] <= 16  # the collapsed block is ~12.6 ha
    assert st["damage_no_event_share"] == 0
    assert r.ls is not None and r.ls.stats["n_scars"] == 3
    out = Path(r.outputs["report"]).parent
    for f in ("los_shift_cm.tif", "possible_damage.tif", "landslide_scars.tif", "figures/motion.png",
              "figures/damage.png", "figures/slides_maps.png", "report.html"):
        assert (out / f).exists(), f
    assert "Wells, D. L." in (out / "report.html").read_text()


def test_quake_without_any_data_says_so(tmp_path):
    from sarcompare.biomass.gcov import NoGCOVError
    from sarcompare.disaster.quake import QuakeConfig, QuakePipeline

    (tmp_path / "g").mkdir()
    cfg = QuakeConfig(event={"time": "2026-08-01", "lat": 11.5, "lon": 76.1, "magnitude": 5.5},
                      gcov_source="LOCAL", gcov_dir=str(tmp_path / "g"), gunw_source="LOCAL",
                      gunw_dir=str(tmp_path / "g"), output_dir=str(tmp_path / "out"))
    with pytest.raises(NoGCOVError, match="No NISAR images or interferograms"):
        QuakePipeline(cfg).run()


# ---------------------------------------------------------------------- app pages
def _landslide_results(data_dir, out_dir):
    from sarcompare.disaster.demo import landslide_demo_config
    from sarcompare.disaster.landslide import LandslidePipeline
    from sarcompare.gui_disaster import show_landslide_results

    show_landslide_results(LandslidePipeline(landslide_demo_config(data_dir, out_dir)).run())


def _quake_results(data_dir, out_dir):
    from sarcompare.disaster.demo import quake_demo_config
    from sarcompare.disaster.quake import QuakePipeline
    from sarcompare.gui_disaster import show_quake_results

    show_quake_results(QuakePipeline(quake_demo_config(data_dir, out_dir)).run())


def test_result_pages(tmp_path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_landslide_results, default_timeout=300,
                               args=(str(tmp_path / "ls"), str(tmp_path / "out")))
    at.run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Possible scars"] == "3" and m["Signal vs noise"].endswith("×")
    at = AppTest.from_function(_quake_results, default_timeout=300, args=(str(tmp_path / "eq"), str(tmp_path / "out")))
    at.run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert m["Earthquake"] == "M6.4" and m["Largest ground shift"].endswith("cm") and m["Possible landslides"] == "3"


def _disaster_page():
    from sarcompare.gui_disaster import page_disaster

    page_disaster()


def test_hazard_picker_steps(monkeypatch):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_disaster_page, default_timeout=60)
    at.run()
    assert not at.exception
    at.radio(key="d_hazard").set_value("⛰️ Landslides").run()
    assert not at.exception and "▶ Find landslides" in [b.label for b in at.button]
    assert any("Wayanad" in o for sb in at.selectbox for o in sb.options)
    at.radio(key="d_hazard").set_value("🌍 Earthquakes").run()
    assert not at.exception and "▶ Analyse the earthquake" in [b.label for b in at.button]
    at.radio(key="q_how").set_value("Type one in").run()
    assert not at.exception and at.number_input(key="q_mag").value == 6.0


def test_a_link_opens_one_hazard():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_disaster_page, default_timeout=60)
    at.query_params["hazard"] = "landslide"  # the website's links: /disasters?hazard=landslide
    at.run()
    assert not at.exception and "▶ Find landslides" in [b.label for b in at.button]


# ---------------------------------------------------------------------- lessons from the real runs
def test_a_season_ends_before_the_trees_freeze():
    """Kullu, December 2026: frozen forest echoed 4 dB weaker than in June and passed for scars."""
    from sarcompare.disaster.landslide import LandslideConfig

    def end(**kw):
        return LandslideConfig(aoi=[77.0, 31.7, 77.1, 31.8], **kw).end

    assert end(event_date="2026-07-01", after_days=170, after_pick="latest") == date(2026, 11, 15)
    assert end(event_date="2026-07-01", after_days=60, after_pick="latest") == date(2026, 8, 30)  # season still running
    assert end(event_date="2026-07-01", after_days=170) == date(2026, 12, 18)  # one event: nothing changes
    assert end(event_date="2026-12-05", after_days=60, after_pick="latest") == date(2027, 2, 3)


def test_regional_change_is_not_a_landslide():
    """Tibet, October 2026: frozen ground and snow lowered HV everywhere; only the local drop is a scar."""
    rng = np.random.default_rng(5)
    cube = -15 + rng.normal(0, 0.4, (6, 120, 120))
    cube[3:] -= 4.0  # the whole area drops by 4 dB after the event (season)
    cube[3:, 50:60, 50:60] -= 6.0  # and one slope fails
    elig = np.ones((120, 120), bool)
    plain, _ = scar_cells(cube, [0, 1, 2], [3, 4, 5], elig, 3.0, 2.0)
    assert plain.mean() > 0.9  # without the surroundings, everything looks like a scar
    rel, drop = scar_cells(cube, [0, 1, 2], [3, 4, 5], elig, 3.0, 2.0, around=(elig, 30))
    kept = keep_patches(rel, 6)
    assert kept[50:60, 50:60].all() and kept.sum() == 100
    assert np.nanmedian(drop[50:60, 50:60]) == pytest.approx(6, abs=0.7)


def test_rupture_pieces_keep_their_offset(tmp_path):
    """Across a rupture the two sides are unwrapped separately and really differ by several cycles."""
    import h5py

    from sarcompare.aoi import AOI
    from sarcompare.disaster.demo import LS_BBOX, LS_DATES, QuakeScene, write_quake_gunw
    from sarcompare.readers.nisar import read_nisar_gunw

    path = tmp_path / ("NISAR_L2_PR_GUNW_033_065_D_022_034_4005_SH_20260720T005417_20260720T005451_"
                       "20260801T005417_20260801T005451_X05010_N_P_J_001.h5")
    write_quake_gunw(path, QuakeScene.for_bbox(), LS_DATES[3], LS_DATES[4], seed=1)
    g = "/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/HH"
    with h5py.File(path, "r+") as h5:
        ph = h5[f"{g}/unwrappedPhase"][()]
        half = ph.shape[0] // 2
        ph[half:] += 6 * np.pi  # the southern side moved three cycles (~36 cm) more
        cc = np.ones(ph.shape, "uint16")
        cc[half:] = 2
        h5[f"{g}/unwrappedPhase"][...] = ph
        h5[f"{g}/connectedComponents"][...] = cc
    aoi = AOI.parse(list(LS_BBOX))
    kept = read_nisar_gunw(path, aoi, align_pieces=False).los.values
    aligned = read_nisar_gunw(path, aoi).los.values
    rows = kept.shape[0]
    step_kept = np.nanmedian(kept[: rows // 3]) - np.nanmedian(kept[-rows // 3:])
    step_aligned = np.nanmedian(aligned[: rows // 3]) - np.nanmedian(aligned[-rows // 3:])
    assert abs(step_kept) > 0.3 and abs(step_aligned) < 0.15


def test_pairs_ranked_by_coverage_and_frames_joined():
    """Tibet, October 2026: the shortest pair covered 1% of the area; coverage comes first."""
    from shapely.geometry import box

    from sarcompare.disaster.quake import pair_groups

    aoi_area = box(0, 0, 10, 10).area

    def p(d1, d2, track, frame, cover):
        return Product("NISAR", "GUNW", f"{track}_{frame}_{d1}", date1=d1, date2=d2, flight_direction="ASCENDING",
                       track=track, frame=frame, extra={"cover": cover, "aoi_area": aoi_area})

    ev = date(2026, 10, 22)
    a, b, c = date(2026, 10, 14), date(2026, 10, 26), date(2026, 11, 7)
    prods = [p(a, b, 40, 18, box(0, 0, 10, 0.1)),  # shortest, but a sliver
             p(date(2026, 10, 2), c, 91, 72, box(0, 0, 10, 6)), p(date(2026, 10, 2), c, 91, 73, box(0, 6, 10, 10)),
             p(date(2026, 9, 20), date(2026, 10, 2), 91, 72, box(0, 0, 10, 6)),
             p(date(2026, 9, 20), date(2026, 10, 2), 91, 73, box(0, 6, 10, 10))]
    groups = pair_groups(prods, ev)
    co, pre, cov = groups[0]
    assert [x.frame for x in co] == [72, 73] and cov == pytest.approx(1.0)
    assert [x.frame for x in pre] == [72, 73] and pre[0].date2 == date(2026, 10, 2)
    assert groups[1][0][0].track == 40 and groups[1][2] == pytest.approx(0.01)
