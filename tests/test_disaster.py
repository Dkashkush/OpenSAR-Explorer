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
    assert peak["open_km2"] > 0.95 * peak["flood_km2"]  # the made-up flood is deep: nothing to say about rice fields
    gj = json.loads(Path(r.outputs["zones_geojson"]).read_text())
    assert gj["features"] and gj["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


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


def test_shallow_water_is_told_from_open_water():
    """Morigaon, July 2026: half of the land under water was rice land at planting time, brighter than the river."""
    from sarcompare.disaster.pipeline import shallow_text
    from sarcompare.disaster.water import open_water

    rng = np.random.default_rng(1)
    img = np.full((60, 60), -8.0)
    img[:10], img[10:25], img[25:40] = -19.0, -18.0, -14.0  # river, flood beside it, planted fields
    img += rng.normal(0, 0.6, img.shape)
    river, flood = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    river[:10], flood[10:40] = True, True
    got = open_water(img[None], (river | flood)[None], flood[None], river)[0]
    assert got[10:25].mean() > 0.97 and got[25:40].mean() < 0.03 and not got[:10].any() and not got[40:].any()
    assert open_water(img[None], flood[None], flood[None], np.zeros_like(river)) is None  # no river to compare with
    assert "129 km²" in shallow_text({"flood_km2": 242.8, "open_km2": 129.3})
    assert shallow_text({"flood_km2": 75.0, "open_km2": 74.0}) == shallow_text({"flood_km2": 5, "open_km2": None}) == ""


def test_token_is_never_written():
    from sarcompare.disaster.pipeline import FloodConfig

    cfg = FloodConfig(aoi=list(DEMO_BBOX), earthdata_token="secret-abc")
    assert "earthdata_token" not in cfg.to_dict() and "secret-abc" not in repr(cfg)


def _flood_results_page(data_dir, out_dir):
    from sarcompare.disaster.demo import flood_demo_config
    from sarcompare.disaster.pipeline import FloodPipeline
    from sarcompare.gui_disaster import show_flood_results

    show_flood_results(FloodPipeline(flood_demo_config(data_dir, out_dir)).run())


def test_flood_results_page(tmp_path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_flood_results_page, default_timeout=300,
                               args=(str(tmp_path / "data"), str(tmp_path / "out")))
    at.run()
    assert not at.exception, at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Flooded at least once"].endswith("km²") and labels["Largest flood (2026)"] in ("26 Jul", "07 Aug")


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
