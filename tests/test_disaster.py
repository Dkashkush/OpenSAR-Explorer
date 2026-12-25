# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters module, floods: water detection, flood logic, frame joining, end to end on the synthetic floodplain."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from sarcompare.disaster import reference as R
from sarcompare.disaster import water as W
from sarcompare.disaster.demo import (CREST, DEMO_BBOX, DEMO_DATES, FLOOD_REACH_M, SECOND_DATES, STORM, WINDY, FloodScene,
                                      flood_demo_config, gcov_name)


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
    on = {date: d for date, d in zip(r.dates, r.by_date)}
    assert all(on[d]["flood_km2"] < 0.5 for d in r.dates if FLOOD_REACH_M[d] == 0)  # dry images stay dry
    assert r.dates[r.peak_index] == CREST and 70 < on[CREST]["flood_km2"] < 82
    assert 25 < on[DEMO_DATES[2]]["flood_km2"] < 45 and 25 < on[WINDY]["flood_km2"] < 45  # rising; the windy image works too
    z = r.zones[0]
    assert z.first == DEMO_DATES[2] and z.last == SECOND_DATES[5]
    assert r.stats["people_max"] > 10_000 and r.stats["cropland_max_ha"] > 5_000
    assert on[CREST]["flooded_veg_km2"] > 5  # under the forest only at the peak
    assert max(d["flooded_veg_km2"] for when, d in on.items() if when != CREST) < 0.5
    assert r.stats["water_balanced_accuracy"] > 0.95
    assert {"search", "load", "reference", "water", "impact", "report"} <= {e.stage for e in events}
    for key in ("flood_extent", "days_flooded", "by_date_csv", "zones_csv", "zones_geojson", "metrics", "report"):
        assert Path(r.outputs[key]).is_file(), key
    rep = Path(r.outputs["report"]).read_text()
    assert "Synthetic demo data" in rep and "Disasters module" in rep and "Pekel" in rep
    peak = on[CREST]
    assert peak["open_km2"] > 0.95 * peak["flood_km2"]  # the made-up flood is deep
    late = {d for d in r.dates if on[d]["rice_km2"] is None}
    assert late == {d for d in r.dates if d > date(2026, 8, 7)}  # too early to tell on the last images of each track
    assert 1.7 < on[DEMO_DATES[1]]["rice_km2"] < 2.2 and r.stats["rice_date"] == str(DEMO_DATES[1])  # planted, not flooded
    assert r.clear and r.stats["error_km2"] < 0.5 and "Rice planting, not counted" in rep
    gj = json.loads(Path(r.outputs["zones_geojson"]).read_text())
    assert gj["features"] and gj["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_two_tracks_catch_the_crest_that_one_misses(flood_run, tmp_path):
    """The crest falls between two passes of the first track. The second one sees it; a storm spoils one of its images."""
    from dataclasses import replace

    from sarcompare.disaster.pipeline import FloodPipeline

    r, _ = flood_run
    assert [(t.number, t.direction, t.images) for t in r.tracks] == [(127, "ASCENDING", 8), (48, "DESCENDING", 7)]
    assert r.dates == sorted(set(DEMO_DATES + SECOND_DATES) - {STORM})
    assert any("11 August" in n.text and "track 48" in n.text for n in r.notes if n.stage == "water")
    assert abs(r.tracks[0].level_db - r.tracks[1].level_db) > 0.4  # another angle, another level
    look = r.stats["second_look"]
    assert look["date"] == str(DEMO_DATES[3]) and look["days"] == -4 and look["other_side"] and 0.8 < look["share"] < 0.9
    assert r.stats["flood_twice_km2"] < r.stats["flood_max_km2"] - 5  # the crest was seen only once
    one = FloodPipeline(replace(r.config, all_tracks=False, output_dir=str(tmp_path))).run()
    assert one.dates == DEMO_DATES and len(one.tracks) == 1 and one.stats["second_look"] is None
    assert one.stats["peak_km2"] < r.stats["peak_km2"] - 10


def test_the_maps_have_smaller_cells_than_the_levels(flood_run):
    """Levels, plants and fields are judged on 40 m cells, water is mapped on 20 m cells inside them."""
    from sarcompare.disaster.pipeline import FloodPipeline

    r, _ = flood_run
    assert r.grid.res == 40 and r.map_grid.res == 20 and r.water[0].shape == tuple(2 * n for n in r.co_pol.shape[1:])
    assert r.map_grid.x[:2].mean() == r.grid.x[0] and r.map_grid.y[-2:].mean() == r.grid.y[-1]
    p = FloodPipeline(r.config)
    p.search()
    s, _ = p.stack(p.groups[0][:1])
    power = 10 ** (s.fine_db[0].astype("float64") / 10)
    ny, nx = r.grid.shape
    coarse = 10 * np.log10(power.reshape(ny, 2, nx, 2).mean(axis=(1, 3)))
    assert np.nanmax(np.abs(coarse - s.hh_db[0])) < 0.05  # the same measurements
    assert s.scenes[0].hv is None  # let go of once it is on the grid


def test_40_m_cells_work_too_but_miss_parts_of_the_narrow_channel(tmp_path, flood_run):
    from dataclasses import replace

    from sarcompare.disaster.pipeline import FloodPipeline

    r = FloodPipeline(replace(flood_run[0].config, resolution_m=40, output_dir=str(tmp_path))).run()
    assert r.map_grid is r.grid and r.grid.res == 40 and r.clear and r.dates[r.peak_index] == CREST
    found = []
    for result in (flood_run[0], r):
        g = result.map_grid
        channel = FloodScene.for_bbox().masks(*np.meshgrid(g.x, g.y))["channel"]
        found.append(result.water[result.peak_index][channel].mean())
    assert found[0] > 0.95 and found[1] < 0.9
    assert r.stats["peak_km2"] == pytest.approx(flood_run[0].stats["peak_km2"], rel=0.02)


def test_the_page_needs_no_maps_after_the_run(flood_run):
    """The app lets go of the maps after a run; what the results page says must stay the same."""
    from copy import copy

    from sarcompare.disaster.report import plain_summary

    r = copy(flood_run[0])
    before = plain_summary(r)
    r.slim()
    assert r.water is None and r.co_pol is None and "Flooded land" in r.web_map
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
        hh, hv = scene.backscatter(X, Y, DEMO_DATES[0], np.random.default_rng(k))
        for frame, rows in ((13, slice(0, half + 5)), (14, slice(half - 5, None))):
            name = gcov_name(d).replace("_013_", f"_{frame:03d}_")
            write_gcov_h5(tmp_path / "g" / name, x, y[rows], hh[rows], hv[rows], d, epsg=32646, track=127,
                          frame=frame, direction="Ascending")
    cfg = FloodConfig(aoi=list(DEMO_BBOX), gcov_source="LOCAL", gcov_dir=str(tmp_path / "g"), resolution_m=80)
    p = FloodPipeline(cfg)
    products = p.search()
    assert len(products) == 6 and "frames 13 + 14 joined" in p.result.notes[0].text
    s, _ = p.stack(products)
    assert len(s.scenes) == 3 and s.scenes[0].frame == "13+14"
    assert np.isfinite(s.hh_db[0]).mean() > 0.9  # both halves present
    whole, half = p.really_seen([products, [x for x in products if x.frame == 13]])
    assert whole > 0.95 and 0.4 < half < 0.6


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


def test_an_image_spoilt_by_a_storm_is_recognised():
    """22 August 2026, track 141: the Brahmaputra only 3 dB darker than the land. A windy but usable image stays."""
    check = lambda land, water: W.WaterCheck(-13.0, water, land, 1, 0, 1, 10, 10)  # noqa: E731
    checks = [check(-7.3, -18.3), check(-7.5, -18.6), check(-8.3, -11.3), None, check(-4.5, -14.1), check(-6.0, -17.6)]
    assert W.unusable(checks).tolist() == [False, False, True, False, False, False]
    assert not W.unusable(checks[1:3]).any()  # two images: nothing to say what is usual


def test_tracks_are_chosen_by_what_they_see():
    from types import SimpleNamespace

    from sarcompare.biomass.gcov import choose_tracks

    def track(number, dates, cover, first=20, direction="ASCENDING"):
        return [SimpleNamespace(track=number, flight_direction=direction, frame=14, date1=date(2026, 6, first) + timedelta(days=12 * k),
                                extra={"footprint_cover": cover}) for k in range(dates)]

    import sarcompare.search as search

    real, search.coverage = search.coverage, lambda g: g[0].extra["footprint_cover"]
    try:
        groups, notes = choose_tracks(track(170, 13, 0.03, 25) + track(120, 12, 0.99, 22, "DESCENDING") + track(98, 13, 1.0)
                                      + track(7, 2, 1.0, 21))
        assert [g[0].track for g in groups] == [98, 120]
        assert "track 98 (ascending, 13 dates, frame 14) and track 120" in notes[0].text
        assert "track 170 (3% of the area, 13 dates)" in notes[0].text and "track 7" in notes[0].text.split("Not used")[1]
        groups, notes = choose_tracks(track(5, 6, 0.4))  # nothing better: used, with a warning
        assert len(groups) == 1 and notes[1].level == "warn" and "40%" in notes[1].text
        # the Kosi, 2026: on paper track 48 sees all of the area, but its images end before the frame does
        found, asked = track(48, 14, 1.0, 23, "DESCENDING") + track(120, 12, 0.99, 22, "DESCENDING") + track(98, 13, 1.0), []

        def look(tracks):
            asked.append([g[0].track for g in tracks])
            return [{48: 0.62, 120: None, 98: 1.0}[g[0].track] for g in tracks]  # None: the masks could not be read

        groups, notes = choose_tracks(found, look=look)
        assert asked == [[48, 98, 120]] and [g[0].track for g in groups] == [98, 120]
        assert "track 48 (62% of the area, 14 dates)" in notes[0].text
        groups, notes = choose_tracks(found, look=look, one=True)
        assert [g[0].track for g in groups] == [98] and "On other days track 120" in notes[0].text
    finally:
        search.coverage = real


def test_images_are_shared_out_between_the_tracks(tmp_path):
    from dataclasses import replace

    from sarcompare.disaster.pipeline import FloodPipeline

    cfg = replace(flood_demo_config(tmp_path / "data", str(tmp_path / "out")), max_dates=10)
    p = FloodPipeline(cfg)
    p.search()
    dates = [sorted({x.date1 for x in g}) for g in p.groups]
    assert [len(d) for d in dates] == [5, 5] and dates[0][0] == DEMO_DATES[0] and dates[1][-1] == SECOND_DATES[-1]
    assert any("16 images are available; 10 spread" in n.text for n in p.result.notes)


def test_a_track_with_too_few_usable_images_is_left_out(tmp_path):
    """The Kosi, 2026: a third track saw the whole area on one date only, and one image cannot show a flood."""
    from dataclasses import replace

    from sarcompare.disaster.pipeline import FloodPipeline

    p = FloodPipeline(replace(flood_demo_config(tmp_path / "data", str(tmp_path / "out")), max_dates=8))
    p.search()
    p.groups[1] = [x for x in p.groups[1] if x.date1 <= CREST][-2:]
    p.map_floods()
    assert len(p.result.tracks) == 1 and {s.track for s in p.result.scenes} == {127}
    assert any("track 48 could not be used: only 2 image(s)" in n.text for n in p.result.notes)


def test_the_latest_monsoon_is_the_one_offered():
    from sarcompare.gui_disaster import monsoon_start

    assert monsoon_start(date(2026, 12, 25)) == monsoon_start(date(2027, 1, 1)) == date(2026, 6, 1)
    assert monsoon_start(date(2027, 5, 31)) == date(2026, 6, 1) and monsoon_start(date(2027, 6, 1)) == date(2027, 6, 1)
    assert monsoon_start(date(2026, 3, 1)) == date(2026, 6, 1)  # no NISAR images over India before


def test_two_passes_on_one_day_stand_side_by_side():
    from sarcompare.disaster.figures import side_by_side

    days = [date(2026, 7, 2), date(2026, 7, 14), date(2026, 7, 14), date(2026, 7, 26)]
    gaps = np.diff(side_by_side(days, 2.0))
    assert gaps.tolist() == [11.0, 2.0, 11.0]


def test_maps_are_packed_eight_cells_to_a_byte():
    from sarcompare.disaster.pipeline import Masks

    rng = np.random.default_rng(2)
    maps = rng.random((4, 7, 9)) < 0.3
    m = Masks((7, 9), [Masks.pack(a) for a in maps])
    assert len(m) == 4 and all(np.array_equal(a, b) for a, b in zip(m, maps)) and m.bits[0].size == 8
    assert np.array_equal(m.any(axis=0), maps.any(axis=0)) and np.array_equal(m.twice(), maps.sum(axis=0) >= 2)
    assert m.any() and not Masks((7, 9), [Masks.pack(np.zeros((7, 9), bool))]).any()


def test_an_image_in_steps_gives_the_same_water_maps():
    img, level = _speckled(np.where(np.arange(120)[None] < 60, -14.0, -9.0) * np.ones((90, 1))), -12.4
    img[3, 4] = np.nan
    steps = W.in_steps(img, level)
    assert steps.dtype == "uint8"
    for d in (-W.LEVEL_SURE_DB, 0, W.LEVEL_SURE_DB):
        assert np.array_equal(W.map_water(img, level + d, 20), W.map_water(W.from_steps(steps, level), level + d, 20))


def test_a_field_one_track_saw_being_planted_is_no_flood_for_the_other(tmp_path):
    """Morigaon, July 2026: the track flying south sees the thinly sown crop too weakly, the other one sees it."""
    from sarcompare.biomass.reference import Grid
    from sarcompare.disaster.pipeline import FloodConfig, FloodPipeline, _Look, Track

    p = FloodPipeline(FloodConfig(aoi=list(DEMO_BBOX)))
    r = p.result
    r.grid = Grid("EPSG:32646", 370020.0 + 40 * np.arange(60), 2906220.0 - 40 * np.arange(50))
    r.map_grid = r.grid.finer(2)
    from sarcompare.disaster.pipeline import Masks

    p.dry_land = np.zeros(r.grid.shape, bool)
    r.permanent = np.zeros(r.map_grid.shape, bool)
    under, field = np.zeros(r.grid.shape, bool), np.zeros(r.grid.shape, bool)
    under[10:40, 10:50], field[10:40, 10:25] = True, True  # water on both; the left part was a rice field
    wide, nothing = Masks.pack(r.on_map(under)), Masks.pack(np.zeros(r.grid.shape, bool))
    r.tracks = [Track(n, d, "1", 1, date(2026, 11, 20), r.permanent, -13.0) for n, d in ((91, "DESCENDING"), (141, "ASCENDING"))]

    def look(track, when, fields):
        from datetime import datetime
        from types import SimpleNamespace

        return _Look(scene=SimpleNamespace(date=when, track=[91, 141][track], direction="", valid_fraction=1.0),
                     start=datetime.combine(when, datetime.min.time()), track=track, level=-13.0, check=None,
                     db=np.zeros(r.grid.shape, "float16"), water=wide, new=wide, core=wide, steps=b"", open=None, grew=fields,
                     fields=fields, judged=True, plants=None, ordinary=False)

    for days, left in ((9, 25), (23, 25), (40, 40)):  # the other track's pass so many days earlier -> width of the flood
        first = date(2026, 7, 26)
        r.tracks[0].driest = first
        p.looks = [look(0, first, nothing), look(1, first - timedelta(days=days), Masks.pack(field))]
        flood, rice = _join_quietly(p)
        k = r.track_of.index(0)
        assert flood[k].sum() == 30 * left * 4 and rice[k].sum() == 30 * (40 - left) * 4


def _join_quietly(p):
    """The joined maps without the parts that need real images (range of the size, notes)."""
    p._mapped = lambda img, level, normal: (np.zeros(p.result.map_grid.shape, bool),) * 3
    import zlib

    for a in p.looks:
        a.steps = zlib.compress(np.zeros(p.result.map_grid.shape, "uint8").tobytes())
    p._water_notes = lambda looks: []
    p.join()
    return p.result.flood, p.result.rice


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
    from sarcompare.disaster.water import as_dark_as_open_water

    rng = np.random.default_rng(1)
    img = np.full((60, 60), -8.0)
    img[:10], img[10:25], img[25:40] = -19.0, -18.0, -14.0  # river, flood beside it, shallow water
    img += rng.normal(0, 0.6, img.shape)
    river, flood = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    river[:10], flood[10:40] = True, True
    got = as_dark_as_open_water(img, river | flood, river)
    assert got[10:25].mean() > 0.97 and got[25:40].mean() < 0.03 and got[40:].mean() < 0.01
    assert as_dark_as_open_water(img, flood, np.zeros_like(river)) is None  # no river to compare with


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
    assert labels["Flooded at least once"] == "75.8 km²" and labels["Flood on 30 Jul"] == "75.8 km²"


def test_flood_results_page_without_a_clear_flood(tmp_path):
    """When the app's own mistakes are as large as the flood, the page counts no people or fields as flooded."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_flood_results_page, default_timeout=300,
                               args=(str(tmp_path / "data"), str(tmp_path / "out"), 100.0))
    at.run()
    assert not at.exception, at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Largest flood"] == "none clear" and labels["Rice planting, not a flood"] == "2 km²"
    assert "People in or beside it" not in labels and any("No clear flood" in m.value for m in at.markdown)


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
