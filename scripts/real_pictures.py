# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Export the arrays behind the real pictures on the website and in the app, from real NISAR runs.

Reading NISAR needs the Earthdata token, which is kept only as a secret of the GitHub repository, so this runs
there (Actions -> "Real pictures"). Each task repeats a run recorded in docs/real-data-results.md and writes small
compressed arrays (.npz) instead of full products; the pictures are drawn from them afterwards.

    python scripts/real_pictures.py flood-maps   --out packs      # Morigaon: water and flood maps, pass by pass
    python scripts/real_pictures.py flood-images --out packs      # Morigaon: radar images at 20 m, speckle-filtered
    python scripts/real_pictures.py kosi         --out packs      # Kosi, Bihar: water and flood maps, pass by pass
    python scripts/real_pictures.py fine-kosi    --out packs      # Kosi river: HH and HV at 20 m, to test the method
    python scripts/real_pictures.py tracks-kosi  --out packs      # Kosi river: the passes of every track, on the same cells
    python scripts/real_pictures.py wayanad      --out packs      # Wayanad: the slopes in NISAR's forest signal (HV)
    python scripts/real_pictures.py quake        --out packs      # Tibet M7.0: line-of-sight shift and coherence
    python scripts/real_pictures.py motion       --out packs      # Mexico City: vertical rate, NISAR and Sentinel-1
    python scripts/real_pictures.py forest       --out packs      # Dehing Patkai: biomass and forest loss

``--demo`` runs the same task on the synthetic data (no account), to test this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

FLOOD = dict(name="morigaon_assam", aoi=[92.10, 26.10, 92.50, 26.40], start="2026-06-01", end="2026-11-30")
FLOOD_DATES = ["2026-06-20", "2026-07-02", "2026-07-14", "2026-07-26", "2026-08-19", "2026-08-31", "2026-09-12",
               "2026-09-24", "2026-10-06", "2026-10-18", "2026-10-30", "2026-11-11", "2026-11-23"]
KOSI = dict(name="kosi_bihar", aoi=[86.50, 25.80, 86.90, 26.15])  # mostly the farmed plain east of the embankments
KOSI_RIVER = dict(name="kosi_river", aoi=[86.28, 25.70, 86.66, 26.06])  # the river between its embankments
WAYANAD = dict(name="wayanad", aoi=[76.08, 11.43, 76.22, 11.53], flight_direction="ASCENDING")
QUAKE = dict(id="us6000u43g", time="2026-10-22T14:33:00+00:00", lat=32.3547, lon=93.8178, depth_km=18.0,
             magnitude=7.0, place="192 km ENE of Nagqu, China")
FOREST = dict(name="dehing_patkai", aoi=[95.50, 27.20, 95.80, 27.40], start="2026-06-01", end="2026-11-30",
              max_dates=12)


def show(ev) -> None:
    if getattr(ev, "progress", None) is None or ev.notes:
        print(f"[{ev.stage}] {ev.message}", flush=True)
    for n in ev.notes:
        print("    " + str(n), flush=True)


def q_db(db: np.ndarray) -> np.ndarray:
    """Decibels as bytes: 0 = no data, then -35 dB + 0.25 dB per step."""
    out = np.where(np.isfinite(db), np.clip(np.round((db + 35) / 0.25), 0, 254) + 1, 0)
    return out.astype("uint8")


def grid_info(grid) -> dict:
    return dict(x0=float(grid.x[0] - grid.res / 2), y0=float(grid.y[0] + grid.res / 2), res=float(grid.res),
                crs=str(grid.crs), ny=int(grid.shape[0]), nx=int(grid.shape[1]))


def save(out: Path, name: str, **arrays) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)


def multitemporal(db: np.ndarray, win: int = 7) -> np.ndarray:
    """Multi-temporal speckle filter (Quegan & Yu 2001): each image keeps its own local mean; the fine detail comes
    from the average over all dates of image / local mean, which averages the speckle away. For display only."""
    import warnings

    from scipy.ndimage import uniform_filter

    lin = 10 ** (db / 10)
    ok = np.isfinite(lin)
    means = np.empty_like(lin, dtype="float32")
    for k in range(len(lin)):
        w = uniform_filter(ok[k].astype("float32"), win)
        means[k] = np.where(w > 0.05, uniform_filter(np.where(ok[k], lin[k], 0).astype("float32"), win)
                            / np.maximum(w, 1e-6), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        detail = np.nanmean(lin / means, axis=0)
        return np.where(ok, 10 * np.log10(means * detail), np.nan)


def _flood_pipeline(demo: bool, **kw):
    from sarcompare.disaster.pipeline import FloodConfig, FloodPipeline

    if demo:
        from dataclasses import replace

        from sarcompare.disaster.demo import flood_demo_config

        cfg = replace(flood_demo_config(), **kw)
    else:
        cfg = FloodConfig(**{**FLOOD, **kw})
    return FloodPipeline(cfg, on_event=show)


def _one_track(demo: bool, dates: list[str] | None = None, **kw):
    """The images of the best track, HH and HV both on 20 m cells, and the pipeline that read them."""
    p = _flood_pipeline(demo, all_tracks=False, resolution_m=20.0, analysis_m=20.0, **kw)
    found = p.search()
    if dates and not demo:  # exactly the passes of the recorded run
        found = [x for x in found if str(x.date1) in dates]
    print("passes:", sorted({str(x.date1) for x in found}), flush=True)
    s, _ = p.stack(found)
    return s, p


def flood_maps(out: Path, demo: bool, pack: str = "flood_maps", **kw) -> None:
    """Water, flood, rice planting and possible water under plants on every pass of every track."""
    p = _flood_pipeline(demo, **kw)
    p.search()
    p.map_floods()
    p.impacts()
    r = p.result
    bits = {k: np.packbits(np.concatenate([m.ravel() for m in getattr(r, a)]))
            for k, a in (("water", "water"), ("flood", "flood"), ("rice", "rice"), ("plants", "flooded_veg"))}
    save(out, pack, **bits, normal=np.packbits(np.stack([t.normal for t in r.tracks])),
         shape=np.array([len(r.scenes), *r.map_grid.shape]),
         meta=json.dumps(dict(grid=grid_info(r.map_grid), dates=[str(d) for d in r.dates], ref_index=r.ref_index,
                              track_of=r.track_of, tracks=[t.to_dict() for t in r.tracks], names=[s.name for s in r.scenes],
                              levels=[float(v) for v in r.levels], by_date=r.by_date, stats=r.stats,
                              judged=[bool(v) for v in r.rice_judged]), default=str))


def flood_images(out: Path, demo: bool) -> None:
    s, _ = _one_track(demo, FLOOD_DATES)
    meta = dict(grid=grid_info(s.grid), dates=[str(d) for d in s.dates])
    hh = multitemporal(s.hh_db)
    for k, d in enumerate(s.dates):  # one file per pass keeps each upload small
        save(out, f"flood_hh_{d}", hh=q_db(hh[k]), meta=json.dumps(meta))
    hv = multitemporal(s.hv_db)
    mid = [k for k, d in enumerate(s.dates) if str(d) in ("2026-07-26", "2026-11-23")] or [0]
    for k in mid:
        save(out, f"flood_hv_{s.dates[k]}", hv=q_db(hv[k]), meta=json.dumps(meta))


def fine(out: Path, demo: bool, area: str, **kw) -> None:
    """HH and HV of every pass of the best track at 20 m as measured (no speckle filter), and the reference maps on the same
    cells: the data behind the tests of the water detection (narrow channels, water with plants in it)."""
    s, p = _one_track(demo, **kw)
    r = p.result
    r.grid = r.map_grid = s.grid
    p.reference()
    meta = json.dumps(dict(grid=grid_info(s.grid), dates=[str(d) for d in s.dates]))
    for k, d in enumerate(s.dates):  # one file per pass keeps each upload small
        save(out, f"fine_{area}_{d}", hh=q_db(s.hh_db[k]), hv=q_db(s.hv_db[k]), meta=meta)
    cover = {k: np.round(100 * np.nan_to_num(v)).astype("uint8") for k, v in r.ref["worldcover"].items()}
    save(out, f"fine_{area}_ref", occurrence=np.nan_to_num(r.ref["occurrence"], nan=255).astype("uint8"), meta=meta,
         people=np.round(10 * r.ref["population"]).astype("uint16"), **cover)


def fine_kosi(out: Path, demo: bool) -> None:
    fine(out, demo, "river", **({} if demo else KOSI_RIVER))


def fine_plain(out: Path, demo: bool) -> None:
    fine(out, demo, "plain", **({} if demo else KOSI))


def fine_morigaon(out: Path, demo: bool) -> None:
    fine(out, demo, "morigaon")


def _track(job) -> list[str]:
    """All passes of one track over an area, read onto the grid that every track shares (runs in a process of its own)."""
    import time

    from sarcompare.biomass.reference import Grid
    from sarcompare.disaster.pipeline import FloodConfig, FloodPipeline

    out, area, kw, crs, products = job
    p = FloodPipeline(FloodConfig(**{**FLOOD, **kw}), on_event=lambda ev: None)
    t0 = time.time()
    st, notes = p.stack(products, Grid.around(p.aoi, crs, 40.0))
    said = []
    for k, s in enumerate(st.scenes):
        meta = dict(grid=grid_info(st.map_grid), coarse=grid_info(st.grid), date=str(s.date), track=s.track,
                    direction=s.direction, frame=str(s.frame), name=s.name, looks=s.looks, valid=s.valid_fraction)
        save(out, f"track_{area}_{s.track:03d}_{s.date}", hh=q_db(st.fine_db[k].astype("float32")), hv=q_db(st.hv_db[k]),
             meta=json.dumps(meta))
        said.append(f"track {s.track} {s.direction} {s.date} frame {s.frame} valid {s.valid_fraction:.0%} {s.name}")
    said.append(f"track {products[0].track}: {len(products)} files in {time.time() - t0:.0f} s")
    return said + [str(n) for n in notes]


def tracks(out: Path, demo: bool, area: str, **kw) -> None:
    """Every pass of every track over an area: HH on 20 m cells and HV on 40 m cells, all on the same grid."""
    from concurrent.futures import ProcessPoolExecutor

    from sarcompare.aoi import AOI
    from sarcompare.biomass.gcov import scan_gcov, search_gcov
    from sarcompare.search import coverage

    cfg = {**FLOOD, **kw}
    if demo:
        from sarcompare.disaster.demo import flood_demo_config

        d = flood_demo_config()
        cfg, found = dict(aoi=d.aoi, name="demo", start=None, end=None), scan_gcov(d.gcov_dir)
    else:
        found = search_gcov(AOI.parse(cfg["aoi"], name=area), *(date.fromisoformat(cfg[k]) for k in ("start", "end")))
    groups: dict = {}
    for x in found:
        groups.setdefault((x.track, x.flight_direction), []).append(x)
    for (track, direction), g in sorted(groups.items()):
        cov = coverage(g)
        print(f"track {track} {direction}: {len(g)} files, {len({x.date1 for x in g})} dates {min(x.date1 for x in g)} to "
              f"{max(x.date1 for x in g)}, frames {sorted({x.frame for x in g})}, modes {sorted({x.extra.get('pols') for x in g})}, "
              f"coverage {'?' if cov is None else format(cov, '.0%')}", flush=True)
    lon = (cfg["aoi"][0] + cfg["aoi"][2]) / 2
    crs = f"EPSG:326{int((lon + 180) // 6) + 1:02d}"
    jobs = [(out, area, cfg, crs, g) for _, g in sorted(groups.items()) if (coverage(g) or 1.0) >= 0.3]
    with ProcessPoolExecutor(4) as ex:
        for said in ex.map(_track, jobs):
            print("\n".join(said), flush=True)


def tracks_kosi(out: Path, demo: bool) -> None:
    tracks(out, demo, "river", **({} if demo else KOSI_RIVER))


def tracks_plain(out: Path, demo: bool) -> None:
    tracks(out, demo, "plain", **({} if demo else KOSI))


def tracks_morigaon(out: Path, demo: bool) -> None:
    tracks(out, demo, "morigaon")


def sentinel1(out: Path, demo: bool, area: str, **kw) -> None:
    """Every Sentinel-1 pass over an area, VV on 20 m and VH on 20 and 40 m cells, on the grid of NISAR's ``tracks``."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from sarcompare.aoi import AOI
    from sarcompare.biomass.gcov import GCOVStages, to_db
    from sarcompare.biomass.reference import Grid
    from sarcompare.readers import rtc
    from sarcompare.search import coverage

    cfg = {**FLOOD, **kw}
    aoi = AOI.parse(cfg["aoi"])
    found = rtc.search_rtc(aoi, cfg["start"], cfg["end"])
    print(len(found), "scenes, for example", found[0].name, found[0].extra["co"], flush=True)
    passes: dict = {}
    for p in found:
        passes.setdefault((p.track, p.flight_direction, p.date1), []).append(p)
    lon = (cfg["aoi"][0] + cfg["aoi"][2]) / 2
    grid = Grid.around(aoi, f"EPSG:326{int((lon + 180) // 6) + 1}", 40.0)
    small = grid.finer(2)

    def one(item):
        (track, way, day), scenes = item
        t0, layers = time.time(), {k: None for k in ("vv", "vh", "vh40")}
        for p in scenes:
            b = rtc.read_rtc(p, aoi, 40.0, 20.0)
            v, x, y, crs, _ = rtc._window(p.extra["cross"], aoi.bounds_in, pad=40.0)
            from sarcompare.biomass.gcov import block_average
            from sarcompare.readers.base import make_da

            vh, fx, fy = block_average(v, x, y, 20.0)
            for key, da, g in (("vv", b.fine, small), ("vh", make_da(to_db(vh), fx, fy, crs, "vh"), small), ("vh40", b.hv, grid)):
                a = GCOVStages._on_grid(da, g)
                layers[key] = a if layers[key] is None else np.where(np.isnan(layers[key]), a, layers[key])
        valid = float(np.isfinite(layers["vv"]).mean())
        meta = dict(grid=grid_info(small), coarse=grid_info(grid), date=str(day), track=track, direction=way, frame="", valid=valid,
                    name=" + ".join(p.name for p in scenes), start=str(scenes[0].extra["start"]))
        save(out, f"s1_{area}_{track:03d}_{day}", hh=q_db(layers["vv"]), hv=q_db(to_db(layers["vh40"])), hv20=q_db(layers["vh"]),
             meta=json.dumps(meta))
        return f"track {track} {way} {day} {len(scenes)} scenes {crs} valid {valid:.0%} {time.time() - t0:.0f} s"

    jobs = [(k, v) for k, v in sorted(passes.items(), key=lambda kv: kv[0][2]) if coverage(v) >= 0.5]
    print(len(passes), "passes,", len(jobs), "see at least half of the area", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
    print(f"all in {time.time() - t0:.0f} s")


def s1_morigaon(out: Path, demo: bool) -> None:
    import requests

    about = requests.get("https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc", timeout=60).json()
    print("licence", about.get("license"), [x for x in about["links"] if x["rel"] in ("license", "describedby")])
    print("providers", about.get("providers"))
    print("description", about.get("description", "")[:3000], flush=True)
    sentinel1(out, demo, "morigaon")


def s1_kosi(out: Path, demo: bool) -> None:
    sentinel1(out, demo, "river", **KOSI_RIVER)


def s1_plain(out: Path, demo: bool) -> None:
    sentinel1(out, demo, "plain", **KOSI)


def kosi(out: Path, demo: bool) -> None:
    flood_maps(out, demo, "kosi_maps", **({} if demo else KOSI))


def kosi_river(out: Path, demo: bool) -> None:
    flood_maps(out, demo, "kosi_river_maps", **({} if demo else KOSI_RIVER))


def wayanad(out: Path, demo: bool) -> None:
    """The median of all passes of the 2026 monsoon at 20 m: speckle averages out, bare tracks stay dark."""
    s, _ = _one_track(demo, **({} if demo else WAYANAD))
    save(out, "wayanad_hv", hv=q_db(np.nanmedian(s.hv_db, axis=0)), hh=q_db(np.nanmedian(s.hh_db, axis=0)),
         meta=json.dumps(dict(grid=grid_info(s.grid), dates=[str(d) for d in s.dates])))


def quake(out: Path, demo: bool) -> None:
    from sarcompare.disaster.quake import QuakeConfig, QuakeEvent, QuakePipeline, area_around

    if demo:
        from sarcompare.disaster.demo import quake_demo_config

        cfg = quake_demo_config()
    else:
        ev = QuakeEvent.from_dict(QUAKE)
        # a wider area than the recorded run, to show the whole pattern, at the interferogram's own 80 m posting
        cfg = QuakeConfig(event=ev, aoi=area_around(ev, half_km=65), name="tibet_m7", resolution_m=80)
    p = QuakePipeline(cfg, on_event=show)
    p.deformation()
    r = p.result
    if r.los is None:
        sys.exit("no interferogram across the earthquake could be read")
    los = np.where(np.isfinite(r.los), np.clip(np.round(r.los * 1e4), -32000, 32000), -32768).astype("int16")
    save(out, "quake_los", los=los, coherence=(np.nan_to_num(r.coh_co) * 200).astype("uint8"),
         meta=json.dumps(dict(grid=grid_info(r.grid), pair=r.co_pair, stats=r.stats, event=r.event.to_dict()),
                         default=str))


def motion(out: Path, demo: bool) -> None:
    from sarcompare.config import Config
    from sarcompare.pipeline import Pipeline

    if demo:
        from sarcompare.demo import demo_config

        cfg = demo_config()
    else:
        cfg = Config.from_yaml("examples/mexico_city.yaml")
        cfg.start, cfg.end, cfg.max_pairs = cfg.start, type(cfg.start)(2026, 3, 1), 16  # the recorded period
        if Path("/mnt/sar").is_dir():
            cfg.data_dir = "/mnt/sar"
    res = Pipeline(cfg).run(download=True)
    arrays, info = {}, {}
    for rm in res.rates:
        mm = rm.rate.values * 1000
        arrays[rm.sensor.lower().replace("-", "")] = np.where(np.isfinite(mm), np.clip(np.round(mm), -3000, 3000),
                                                              -32768).astype("int16")
        info[rm.sensor] = dict(pairs=rm.n_pairs, start=str(rm.date_start), end=str(rm.date_end),
                               geometry=rm.geometry, component=rm.component, noise_mm=rm.noise_rate * 1000)
    a = res.rates[0].rate
    res_m = abs(float(a.x[1] - a.x[0]))
    metrics = json.loads(Path(res.outputs["metrics"]).read_text()) if res.outputs.get("metrics") else {}
    save(out, "motion_rates", **arrays,
         meta=json.dumps(dict(grid=dict(x0=float(a.x.min()) - res_m / 2, y0=float(a.y.max()) + res_m / 2, res=res_m,
                                        crs=str(a.rio.crs), ny=int(a.shape[0]), nx=int(a.shape[1]),
                                        north_up=bool(a.y[0] > a.y[-1])),
                              sensors=info, comparison=metrics.get("comparison"), gnss=metrics.get("gnss")),
                         default=str))


def forest(out: Path, demo: bool) -> None:
    from sarcompare.biomass.pipeline import ForestConfig, ForestPipeline

    if demo:
        from sarcompare.biomass.demo import forest_demo_config

        cfg = forest_demo_config()
    else:
        cfg = ForestConfig(**FOREST)
    r = ForestPipeline(cfg, on_event=show).run()
    agb = np.where(np.isfinite(r.agb), np.clip(np.round(r.agb), 0, 65000), 65535).astype("uint16")
    save(out, "forest_biomass", agb=agb, saturated=np.packbits(np.nan_to_num(r.saturated).astype(bool)),
         forest=np.packbits(r.forest), zones=np.nan_to_num(r.zone_map).astype("uint8"), hv=q_db(r.hv_now_db),
         meta=json.dumps(dict(grid=grid_info(r.grid), dates=[str(d) for d in r.dates], stats=r.stats), default=str))


TASKS = {"flood-maps": flood_maps, "flood-images": flood_images, "kosi": kosi, "kosi-river": kosi_river,
         "fine-kosi": fine_kosi, "fine-plain": fine_plain, "fine-morigaon": fine_morigaon,
         "tracks-morigaon": tracks_morigaon, "tracks-kosi": tracks_kosi, "tracks-plain": tracks_plain,
         "s1-morigaon": s1_morigaon, "s1-kosi": s1_kosi, "s1-plain": s1_plain,
         "wayanad": wayanad, "quake": quake, "motion": motion, "forest": forest}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", choices=list(TASKS))
    ap.add_argument("--out", default="packs")
    ap.add_argument("--demo", action="store_true", help="use the synthetic data (tests this script)")
    a = ap.parse_args()
    TASKS[a.task](Path(a.out), a.demo)


if __name__ == "__main__":
    main()
