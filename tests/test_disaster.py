# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters module, floods: water detection, flood logic, frame joining, end to end on the synthetic floodplain."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from sarcompare.disaster import reference as R
from sarcompare.disaster import water as W
from sarcompare.disaster.demo import DEMO_BBOX, DEMO_DATES, PEAK, FloodScene, flood_demo_config, gcov_name


@pytest.fixture(scope="module")
def flood_run(tmp_path_factory):
    from sarcompare.disaster.pipeline import FloodPipeline

    root = tmp_path_factory.mktemp("flood")
    events = []
    return FloodPipeline(flood_demo_config(root / "data", str(root / "out")), on_event=events.append).run(), events


def test_jrc_tile_names():
    assert R.jrc_tiles((92.1, 26.1, 92.5, 26.4)) == ["90E_30N"]
    assert R.jrc_tiles((86.5, 25.8, 86.9, 26.15)) == ["80E_30N"]
    assert R.jrc_urls((92.1, 26.1, 92.5, 26.4))[0].endswith("occurrence/occurrence_90E_30Nv1_4_2021.tif")


def test_known_water_level_is_lowered_for_moving_rivers():
    occ = np.zeros((50, 50))
    occ[:10] = 65  # a braided river: never above 90 %, often wet
    water, land, level = W.reference_classes(occ, None, min_cells=100)
    assert level == 60 and water[:10].all() and not water[10:].any() and land[10:].all()


def test_levels_stay_close_and_speckle_is_cleaned():
    checks = [W.WaterCheck(-14.0, -22, -8, 1, 0, 1, 10, 10), None, W.WaterCheck(-20.0, -25, -8, 1, 0, 1, 10, 10),
              W.WaterCheck(-13.5, -22, -8, 1, 0, 1, 10, 10)]
    levels, med = W.stable_thresholds(checks)
    assert med == pytest.approx(-14.0) and levels[1] == med and levels[2] == pytest.approx(-15.0)
    cube = np.full((1, 30, 30), -8.0)
    cube[0, 5:15, 5:15] = -22.0  # a pond
    cube[0, 25, 25] = -22.0  # one speckle cell
    water = W.water_maps(cube, np.array([-14.0]))
    assert water[0, 5:15, 5:15].all() and not water[0, 25, 25]


def _speckled(db, seed=5, looks=10):
    """An image in dB with the speckle that a 20 m cell of NISAR has."""
    return (db + 10 * np.log10(np.random.default_rng(seed).gamma(looks, 1 / looks, db.shape))).astype("float32")


def test_a_narrow_channel_is_mapped_and_dry_sand_is_not():
    """A channel 60 m wide shows on 20 m cells. Sand just under the water level has no dark core, so it does not count."""
    level, land = -13.8, np.full((200, 200), -8.0)
    channel, sand, pond = (np.zeros((200, 200), bool) for _ in range(3))
    channel[:, 100:103], sand[20:60, 20:60], pond[120:126, 30:36] = True, True, True
    img = _speckled(np.select([channel | pond, sand], [-19.0, level - 0.8], land))
    found = W.map_water(W.despeckle(img, 20), level, 20)
    assert found[channel].mean() > 0.97 and found[pond].mean() > 0.97
    assert found[sand].mean() < 0.02 and found[~(channel | sand | pond)].mean() < 0.005
    coarse = 10 * np.log10((10 ** (img / 10)).reshape(100, 2, 100, 2).mean(axis=(1, 3)))
    assert W.water_maps(coarse[None], np.array([level]))[0][:, 49:53].mean() < 0.1  # the same channel on 40 m cells


def test_specks_and_river_rims_are_no_flood():
    dark, core = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    dark[5:8, 5:8] = dark[5:7, 20:25] = dark[5:7, 40:45] = True  # 9 cells (0.36 ha), and twice 10 cells (0.4 ha)
    core[5:8, 5:8] = core[5, 20:25] = core[5, 40:44] = True  # the last one has too little of a dark core
    kept = W.patches(dark, core, 20)
    assert kept[5:7, 20:25].all() and kept.sum() == 10
    river, today = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    river[:, 20:30], today[:, 20:31], today[40:50, 31:36] = True, True, True  # one cell wider, and a real flood beside it
    flood = W.new_water(today, river, today, 20)
    assert not flood[:38].any() and flood[40:50, 30:36].all()


def test_water_between_low_plants_is_a_class_of_its_own():
    """Between reeds both channels fall, but not as far as over open water. Fields that dry out do not count: they lie far
    from the water, or were as dark before."""
    hh, hv, water = np.full((6, 60, 60), -8.0), np.full((6, 60, 60), -15.0), np.zeros((6, 60, 60), "float32")
    flood, reeds, far, bare = (slice(None), slice(10, 20)), (slice(None), slice(20, 24)), (slice(None), slice(45, 55)), (
        slice(0, 20), slice(2, 8))
    hh[3][flood], hv[3][flood], water[3][flood] = -19, -26, 1
    hh[3][reeds], hv[3][reeds], hh[3][far], hv[3][far] = -12.5, -19, -12.5, -19
    for k in range(4):
        hh[k][bare], hv[k][bare] = -12.5, -19  # bare until the crop grows
    levels, drier = np.full(6, -13.8), np.array([True, True, False, False, True, True])
    found = W.water_under_plants(hh, hv, levels, water, drier, 40)
    assert found[3][reeds].mean() > 0.95 and not found[[0, 1, 2, 4, 5]].any()
    assert not found[3][flood].any() and not found[3][far].any() and not found[3][bare].any()


def test_duration_counts_the_time_each_image_stands_for():
    dates = [date(2026, 7, 1) + timedelta(days=12 * k) for k in range(5)]
    flags = np.zeros((5, 1, 1), bool)
    flags[1:4] = True
    assert W.duration_days(flags, dates)[0, 0] == pytest.approx(36)


def test_flood_demo_end_to_end(flood_run):
    r, events = flood_run
    km2 = [d["flood_km2"] for d in r.by_date]
    assert r.peak_index in (PEAK, PEAK + 1) and r.dates[r.ref_index] == DEMO_DATES[-1]
    assert km2[0] < 0.5 and km2[1] < 0.5 and km2[-2] < 0.5  # dry images stay dry
    assert 65 < max(km2) < 85 and 25 < km2[2] < 45  # rising, peak, (wind-roughened) falling
    assert 25 < km2[5] < 45  # the windy image still finds its water
    z = r.zones[0]
    assert z.first == DEMO_DATES[2] and z.last == DEMO_DATES[5] and z.days == pytest.approx(48)
    assert r.stats["people_max"] > 10_000 and r.stats["cropland_max_ha"] > 5_000
    veg = [d["flooded_veg_km2"] for d in r.by_date]
    assert veg[PEAK] > 5 and max(veg[:2] + veg[6:]) < 0.5  # under the forest only at the peak
    assert r.stats["water_balanced_accuracy"] > 0.95
    assert {"search", "load", "reference", "water", "impact", "report"} <= {e.stage for e in events}
    for key in ("flood_extent", "days_flooded", "by_date_csv", "zones_csv", "zones_geojson", "metrics", "report"):
        assert Path(r.outputs[key]).is_file(), key
    rep = Path(r.outputs["report"]).read_text()
    assert "Synthetic demo data" in rep and "Disasters module" in rep and "Pekel" in rep
    peak = r.by_date[r.peak_index]
    assert peak["open_km2"] > 0.95 * peak["flood_km2"]  # the made-up flood is deep
    assert [d["rice_km2"] is None for d in r.by_date] == [False] * 5 + [True] * 3  # too early to tell on the last three
    assert 1.7 < r.by_date[1]["rice_km2"] < 2.2 and r.stats["rice_date"] == str(DEMO_DATES[1])  # planted, not flooded
    assert r.clear and r.stats["error_km2"] < 0.5 and "Rice planting, not counted" in rep
    gj = json.loads(Path(r.outputs["zones_geojson"]).read_text())
    assert gj["features"] and gj["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_the_maps_have_smaller_cells_than_the_levels(flood_run):
    """Levels, plants and fields are judged on 40 m cells, water is mapped on 20 m cells inside them."""
    from sarcompare.disaster.pipeline import FloodPipeline

    r, _ = flood_run
    assert r.grid.res == 40 and r.map_grid.res == 20 and r.water.shape[1:] == tuple(2 * n for n in r.hh_db.shape[1:])
    assert r.map_grid.x[:2].mean() == r.grid.x[0] and r.map_grid.y[-2:].mean() == r.grid.y[-1]
    assert r.fine_db is None  # let go of once the water is mapped
    p = FloodPipeline(r.config)
    p.search()
    p.load()
    power = 10 ** (p.result.fine_db[0].astype("float64") / 10)
    ny, nx = r.grid.shape
    coarse = 10 * np.log10(power.reshape(ny, 2, nx, 2).mean(axis=(1, 3)))
    assert np.nanmax(np.abs(coarse - p.result.hh_db[0])) < 0.05  # the same measurements


def test_40_m_cells_work_too_but_miss_parts_of_the_narrow_channel(tmp_path, flood_run):
    from dataclasses import replace

    from sarcompare.disaster.pipeline import FloodPipeline

    r = FloodPipeline(replace(flood_run[0].config, resolution_m=40, output_dir=str(tmp_path))).run()
    assert r.map_grid is r.grid and r.grid.res == 40 and r.clear
    found = []
    for result in (flood_run[0], r):
        g = result.map_grid
        channel = FloodScene.for_bbox().masks(*np.meshgrid(g.x, g.y))["channel"]
        found.append(result.water[result.peak_index][channel].mean())
    assert found[0] > 0.95 and found[1] < 0.9
    assert r.by_date[r.peak_index]["flood_km2"] == pytest.approx(flood_run[0].by_date[PEAK]["flood_km2"], rel=0.02)


def test_the_page_needs_no_maps_after_the_run(flood_run):
    """The app lets go of the maps after a run; what the results page says must stay the same."""
    from copy import copy

    from sarcompare.disaster.report import plain_summary

    r = copy(flood_run[0])
    before = plain_summary(r)
    r.slim()
    assert r.water is None and r.hh_db is None and "Flooded land" in r.web_map
    assert plain_summary(r) == before and flood_run[0].water is not None


def test_summary_and_map(flood_run):
    from sarcompare.disaster.report import plain_summary
    from sarcompare.disaster.webmap import flood_map

    r, _ = flood_run
    text = " ".join(t for _, t in plain_summary(r))
    assert "Largest flood on" in text and "people" in text and "IMD" in text
    html = flood_map(r).get_root().render()
    assert "Flooded land" in html and "Normal water" in html


def test_two_frames_of_one_pass_are_joined(tmp_path):
    """An area across a frame boundary: the two frames of each date are joined into one image."""
    from pyproj import Transformer

    from sarcompare.biomass.demo import write_gcov_h5
    from sarcompare.disaster.pipeline import FloodConfig, FloodPipeline

    scene = FloodScene.for_bbox()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32646", always_xy=True)
    w, s, e, n = DEMO_BBOX
    xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
    res = 40.0
    x = np.arange(np.floor(min(xs) / res) * res - 500, max(xs) + 500, res) + res / 2
    y = np.arange(np.ceil(max(ys) / res) * res + 500, min(ys) - 500, -res) - res / 2
    X, Y = np.meshgrid(x, y)
    half = y.size // 2
    (tmp_path / "g").mkdir()
    for k, d in enumerate(DEMO_DATES[:3]):
        hh, hv = scene.backscatter(X, Y, 0, np.random.default_rng(k))
        for frame, rows in ((13, slice(0, half + 5)), (14, slice(half - 5, None))):
            name = gcov_name(d, k).replace("_013_", f"_{frame:03d}_")
            write_gcov_h5(tmp_path / "g" / name, x, y[rows], hh[rows], hv[rows], d, epsg=32646, track=127,
                          frame=frame, direction="Ascending")
    cfg = FloodConfig(aoi=list(DEMO_BBOX), gcov_source="LOCAL", gcov_dir=str(tmp_path / "g"), resolution_m=80)
    p = FloodPipeline(cfg)
    products = p.search()
    assert len(products) == 6 and "frames 13 + 14 joined" in p.result.notes[0].text
    p.load()
    assert len(p.result.scenes) == 3 and p.result.scenes[0].frame == "13+14"
    assert np.isfinite(p.result.hh_db[0]).mean() > 0.9  # both halves present


def test_rice_planting_is_told_from_a_flood():
    """Kosi plain, July 2026: fields filled for planting go as dark as in a flood; the young crop gives them away."""
    dates = [date(2026, 6, 20) + timedelta(days=12 * k) for k in range(9)]
    planted, drained, drowned = slice(5, 25), slice(35, 55), slice(65, 85)
    hh, hv = np.full((9, 90, 40), -9.0), np.full((9, 90, 40), -16.0)
    for rows, levels in (
            (planted, [(-11, -19), (-11, -19), (-16, -23), (-16.5, -23.5), (-8.5, -21), (-6, -20), (-4, -19), (-1, -18), (-1, -17)]),
            (drained, [(-11, -18), (-14, -20.5), (-17, -22), (-17, -22), (-15, -21), (-14, -21), (-11, -19), (-9, -18), (-8, -17)]),
            (drowned, [(-3, -17), (-2, -17), (-16, -23), (-16, -23), (-9, -19), (-5, -18), (-3, -17), (-2, -17), (-2, -17)])):
        for k, (a, b) in enumerate(levels):
            hh[k, rows], hv[k, rows] = a, b
    rng = np.random.default_rng(3)
    hh, hv = hh + rng.normal(0, 0.8, hh.shape), hv + rng.normal(0, 0.8, hv.shape)
    under = W.clean(hh < -12.5)
    rice, judged = W.rice_planting(hh, hv, under, dates)
    assert judged.tolist() == [True] * 6 + [False] * 3  # the last three have no image five weeks later
    assert rice[2:4, planted][under[2:4, planted]].mean() > 0.98
    assert not rice[:, drained].any() and not rice[:, drowned].any()  # a flood that drained, and one over a standing crop
    assert not W.rice_planting(hh, hv, under, dates, cropland=np.zeros((90, 40), bool))[0].any()
    assert not W.rice_planting(hh[:4], hv[:4], under[:4], dates[:4])[1][2:].any()  # just after planting: too early to tell


def _result(rows, error_km2, **stats):
    from types import SimpleNamespace

    from sarcompare.disaster.pipeline import FloodConfig, FloodResult

    keys = ("date", "flood_km2", "open_km2", "rice_km2", "people", "cropland_ha")
    r = FloodResult(FloodConfig(aoi=list(DEMO_BBOX)), scenes=[SimpleNamespace(date=date.fromisoformat(v[0])) for v in rows],
                    by_date=[dict(zip(keys, v)) for v in rows], rice_judged=np.zeros(len(rows), bool))
    r.stats.update(error_km2=error_km2, flood_max_km2=60.0, **stats)
    return r


def test_the_summary_says_when_a_flood_is_not_clear_or_too_recent():
    from sarcompare.disaster.report import plain_summary

    kosi = _result([("2026-07-26", 12.0, 9.0, 203.0, 700, 1100), ("2026-11-23", 22.1, 1.0, None, 890, 2179)], 19.0,
                   rice_date="2026-07-26", rice_km2=203.0)
    text = [t for _, t in plain_summary(kosi)]
    assert not kosi.clear and text[0].startswith("No clear flood") and "22.1 km²" in text[0] and "19 km²" in text[0]
    assert "203 km² of fields" in text[1] and not any("Largest flood" in t for t in text)
    new = _result([("2026-07-14", 80.0, 40.0, None, 5000, 7900), ("2026-07-26", 5.0, 5.0, None, 10, 400)], 6.0,
                  peak_range_km2=[66.0, 97.0])
    text = " ".join(t for _, t in plain_summary(new))
    assert new.clear and "Largest flood on 2026-07-14: 80.0 km²" in text and "too recent to tell a flood from rice" in text
    assert "About 40 km² of the flood is as dark as open water" in text and "it would be 66 or 97 km²" in text


def test_shallow_water_is_told_from_open_water():
    """Flood water beside the river is as dark as the river; shallow or patchy water is brighter."""
    from sarcompare.disaster.water import open_water

    rng = np.random.default_rng(1)
    img = np.full((60, 60), -8.0)
    img[:10], img[10:25], img[25:40] = -19.0, -18.0, -14.0  # river, flood beside it, shallow water
    img += rng.normal(0, 0.6, img.shape)
    river, flood = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    river[:10], flood[10:40] = True, True
    got = open_water(img[None], (river | flood)[None], flood[None], river)[0]
    assert got[10:25].mean() > 0.97 and got[25:40].mean() < 0.03 and not got[:10].any() and not got[40:].any()
    assert open_water(img[None], flood[None], flood[None], np.zeros_like(river)) is None  # no river to compare with


def test_token_is_never_written():
    from sarcompare.disaster.pipeline import FloodConfig

    cfg = FloodConfig(aoi=list(DEMO_BBOX), earthdata_token="secret-abc")
    assert "earthdata_token" not in cfg.to_dict() and "secret-abc" not in repr(cfg)


def _flood_results_page(data_dir, out_dir, error_km2=None):
    from sarcompare.disaster.demo import flood_demo_config
    from sarcompare.disaster.pipeline import FloodPipeline
    from sarcompare.gui_disaster import show_flood_results

    r = FloodPipeline(flood_demo_config(data_dir, out_dir)).run()
    if error_km2 is not None:
        r.stats["error_km2"] = error_km2
    r.slim()  # as the app does after a run
    show_flood_results(r)


def test_flood_results_page(tmp_path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_flood_results_page, default_timeout=300,
                               args=(str(tmp_path / "data"), str(tmp_path / "out")))
    at.run()
    assert not at.exception, at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Flooded at least once"].endswith("km²") and labels["Largest flood (2026)"] in ("26 Jul", "07 Aug")


def test_flood_results_page_without_a_clear_flood(tmp_path):
    """When the app's own mistakes are as large as the flood, the page counts no people or fields as flooded."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_flood_results_page, default_timeout=300,
                               args=(str(tmp_path / "data"), str(tmp_path / "out"), 100.0))
    at.run()
    assert not at.exception, at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Largest flood"] == "none clear" and labels["Rice planting, not a flood"] == "2 km²"
    assert "People living there" not in labels and any("No clear flood" in m.value for m in at.markdown)


def _disaster_page():
    from sarcompare.gui_disaster import page_disaster

    page_disaster()


def test_disaster_page_steps():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_disaster_page, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Morigaon" in o for sb in at.selectbox for o in sb.options)
    assert "▶ Map floods" in [b.label for b in at.button]
