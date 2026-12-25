# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Command-line interface.

    sarcompare demo                         # synthetic end-to-end run, no credentials needed
    sarcompare search  config.yaml          # list what is available and what would be used
    sarcompare run     config.yaml          # search, download, compare, report
    sarcompare hyp3    config.yaml [--order] # Sentinel-1 interferograms from ASF HyP3 where none are ready-made
"""

from __future__ import annotations

import argparse
import sys

from .config import Config
from .pipeline import Pipeline


def _load(args) -> Config:
    cfg = Config.from_yaml(args.config)
    if getattr(args, "output_dir", None):
        cfg.output_dir = args.output_dir
    if getattr(args, "max_pairs", None):
        cfg.max_pairs = args.max_pairs
    if getattr(args, "data_dir", None):
        cfg.data_dir = args.data_dir
    if getattr(args, "s1_source", None):
        cfg.s1_source = args.s1_source
    return cfg


def cmd_search(args) -> int:
    p = Pipeline(_load(args))
    nisar, s1 = p.search()
    print("\nSelected pairs:")
    for prod in nisar + s1:
        row = prod.to_row()
        size = f"{row['size_mb']} MB" if row["size_mb"] else ""
        print(f"  {row['sensor']:<11} {row['date1']} → {row['date2']} ({row['span_days']} d) "
              f"{row['direction']} track {row['track']}  {size}")
    return 0


def cmd_run(args) -> int:
    result = Pipeline(_load(args)).run(download=not args.no_download)
    print(f"\nReport: {result.outputs['report']}")
    return 0


def cmd_hyp3(args) -> int:
    """Plan (and with --order, submit) Sentinel-1 interferograms on ASF HyP3 matching the NISAR pairs."""
    from .hyp3 import find_products

    p = Pipeline(_load(args))
    p.search()
    pairs, notes = p.hyp3_plan()
    for n in notes:
        print("  " + n.text)
    print(f"\nSentinel-1 pairs to order from ASF HyP3 ({len(pairs)}):")
    for q in pairs:
        print(f"  {q.date1} → {q.date2} ({q.span_days} d) {q.direction.lower()} track {q.path} {q.platform}, "
              f"covers {q.cover:.0%}\n    {q.reference}\n    {q.secondary}")
    from .hyp3 import HyP3Error, access_problem

    client = p._hyp3()
    info = client.user()
    credits = info.get("remaining_credits")  # the account's user name is not printed
    try:
        access_problem(info)
    except HyP3Error as e:
        print(f"\n{e}")
    print(f"\nHyP3 credits left this month: {'no limit' if credits is None else f'{credits:,.0f}'}; "
          f"one pair costs about {client.cost():.0f}.")
    _, counts, status_notes = find_products(client, p.aoi)
    for n in status_notes:
        print("  " + n.text)
    if args.order or args.check_only:
        res = p.hyp3_order(pairs, validate_only=args.check_only)
        for n in res.notes:
            print("  " + n.text)
        if res.skipped:
            print(f"  {res.skipped} pair(s) were already ordered and were not sent again.")
    elif pairs:
        print("\nNothing was ordered. Add --order to submit these jobs (it uses free HyP3 credits; jobs are "
              "publicly visible). Then run the same config again later: finished results are found automatically.")
    return 0


def cmd_demo(args) -> int:
    from .demo import demo_config

    cfg = demo_config(args.data_dir, args.output_dir)
    result = Pipeline(cfg).run(download=False)
    print(f"\nReport: {result.outputs['report']}")
    return 0


def cmd_forest(args) -> int:
    """Forests & Biomass: biomass and forest loss from NISAR GCOV for one area (or the synthetic demo)."""
    from .biomass.demo import forest_demo_config
    from .biomass.pipeline import ForestConfig, ForestPipeline
    from .biomass.report import plain_summary

    if args.demo:
        cfg = forest_demo_config(args.data_dir or "data/demo_forest", args.output_dir or "outputs")
    else:
        if not args.bbox:
            print("error: give --bbox WEST SOUTH EAST NORTH (or --demo)", file=sys.stderr)
            return 2
        cfg = ForestConfig(aoi=list(args.bbox), name=args.name, start=args.start, end=args.end,
                           gcov_source="LOCAL" if args.gcov_dir else "ASF", gcov_dir=args.gcov_dir,
                           flight_direction=args.direction, output_dir=args.output_dir or "outputs")
    for key in ("max_dates", "resolution_m", "drop_db", "min_zone_ha"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))

    def show(ev):
        print(f"[{ev.stage}] {ev.message}")
        for n in ev.notes:
            print(f"    {n}")

    r = ForestPipeline(cfg, on_event=show).run()
    print("\nIn short:")
    for _, text in plain_summary(r):
        print("  - " + text.replace("**", ""))
    if r.zones:
        print(f"\n{'zone':>4}  {'type':<46} {'ha':>8}  {'lat':>9} {'lon':>9}  when")
        for z in r.zones[:40]:
            row = z.to_row()
            print(f"{row['zone']:>4}  {row['type']:<46} {row['area_ha']:>8.1f}  {row['latitude']:>9.4f} "
                  f"{row['longitude']:>9.4f}  {row['when']}")
    print(f"\nReport: {r.outputs.get('report')}")
    return 0


def cmd_flood(args) -> int:
    """Disasters module, floods: water and floods from NISAR GCOV for one area (or the synthetic demo)."""
    from .disaster.demo import flood_demo_config
    from .disaster.pipeline import FloodConfig, FloodPipeline
    from .disaster.report import plain_summary

    if args.demo:
        cfg = flood_demo_config(args.data_dir or "data/demo_flood", args.output_dir or "outputs")
    else:
        if not args.bbox:
            print("error: give --bbox WEST SOUTH EAST NORTH (or --demo)", file=sys.stderr)
            return 2
        cfg = FloodConfig(aoi=list(args.bbox), name=args.name, start=args.start, end=args.end,
                          gcov_source="LOCAL" if args.gcov_dir else "ASF", gcov_dir=args.gcov_dir,
                          flight_direction=args.direction, output_dir=args.output_dir or "outputs")
    cfg.all_tracks = not args.one_track
    for key in ("max_dates", "resolution_m", "min_zone_ha"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))

    def show(ev):
        print(f"[{ev.stage}] {ev.message}")
        for n in ev.notes:
            print(f"    {n}")

    r = FloodPipeline(cfg, on_event=show).run()
    print("\nIn short:")
    for _, text in plain_summary(r):
        print("  - " + text.replace("**", ""))
    print("\nImage by image:")
    driest = {(t.number, t.driest) for t in r.tracks}
    for d, day in zip(r.by_date, r.dates):
        people = "" if d["people"] is None else f", {d['people']:,.0f} people"
        print(f"  {d['date']} track {d['track']}{' (driest)' if (d['track'], day) in driest else ''}: water {d['water_km2']:,.1f} km², "
              f"flood {d['flood_km2']:,.1f} km²{people}"
              + (f", rice planting {d['rice_km2']:,.1f} km²" if d["rice_km2"] else ""))
    print(f"\nReport: {r.outputs.get('report')}")
    return 0


def _show(ev):
    print(f"[{ev.stage}] {ev.message}")
    for n in ev.notes:
        print(f"    {n}")


def cmd_landslide(args) -> int:
    """Disasters module, landslides: fresh scars on forested slopes after a rain or earthquake date."""
    from .disaster.demo import landslide_demo_config
    from .disaster.landslide import LandslideConfig, LandslidePipeline
    from .disaster.report import landslide_summary

    if args.demo:
        cfg = landslide_demo_config(args.data_dir or "data/demo_landslide", args.output_dir or "outputs")
    else:
        if not args.bbox or not args.event_date:
            print("error: give --bbox WEST SOUTH EAST NORTH and --event-date YYYY-MM-DD (or --demo)", file=sys.stderr)
            return 2
        cfg = LandslideConfig(aoi=list(args.bbox), name=args.name, event_date=args.event_date,
                              gcov_source="LOCAL" if args.gcov_dir else "ASF", gcov_dir=args.gcov_dir,
                              flight_direction=args.direction, output_dir=args.output_dir or "outputs",
                              after_pick="latest" if args.season else "nearest")
    for key in ("before_days", "after_days", "max_before", "max_after", "resolution_m", "min_slope_deg", "drop_db",
                "min_area_ha"):
        if getattr(args, key, None) is not None:
            setattr(cfg, key, getattr(args, key))
    r = LandslidePipeline(cfg, on_event=_show).run()
    print("\nIn short:")
    for _, text in landslide_summary(r):
        print("  - " + text.replace("**", ""))
    for z in r.zones[:15]:
        print(f"  scar {z.id}: {z.area_ha:,.1f} ha at {z.lat:.4f} N {z.lon:.4f} E, slope {z.slope_deg:.0f}°, "
              f"HV -{z.drop_db:.1f} dB ({z.label})")
    print(f"\nReport: {r.outputs.get('report')}")
    return 0


def cmd_quake(args) -> int:
    """Disasters module, earthquakes: ground movement, possible damage and triggered landslides."""
    from .disaster.demo import quake_demo_config
    from .disaster.quake import INDIA_REGION, QuakeConfig, QuakePipeline, usgs_events
    from .disaster.report import quake_summary

    if args.demo:
        cfg = quake_demo_config(args.data_dir or "data/demo_quake", args.output_dir or "outputs")
    else:
        if args.lat is not None and args.lon is not None and args.date and args.magnitude:
            event = {"time": args.date, "lat": args.lat, "lon": args.lon, "magnitude": args.magnitude,
                     "depth_km": args.depth_km or 10.0, "place": args.place or ""}
        else:
            found = usgs_events(INDIA_REGION, args.since, None, args.min_magnitude)
            if args.usgs_id:
                found = [e for e in found if e.id == args.usgs_id]
            if not found:
                print("error: no matching earthquake in the USGS catalogue; give --lat --lon --date --magnitude",
                      file=sys.stderr)
                return 2
            event = found[0]
            print(f"Earthquake: {event.label()} ({event.id})")
        cfg = QuakeConfig(event=event, aoi=list(args.bbox) if args.bbox else None, name=args.name,
                          gcov_source="LOCAL" if args.gcov_dir else "ASF", gcov_dir=args.gcov_dir,
                          gunw_source="LOCAL" if args.gunw_dir else "ASF", gunw_dir=args.gunw_dir,
                          flight_direction=args.direction, output_dir=args.output_dir or "outputs")
    if args.resolution_m:
        cfg.resolution_m = args.resolution_m
    r = QuakePipeline(cfg, on_event=_show).run()
    print("\nIn short:")
    for _, text in quake_summary(r):
        print("  - " + text.replace("**", ""))
    print(f"\nReport: {r.outputs.get('report')}")
    return 0


def cmd_gui(args) -> int:
    """Open the graphical interface in the web browser (it runs locally; nothing is uploaded)."""
    from pathlib import Path

    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print("The GUI needs streamlit: pip install -e \".[app]\"", file=sys.stderr)
        return 1
    gui = Path(__file__).with_name("gui.py")
    sys.argv = ["streamlit", "run", str(gui), "--server.port", str(args.port),
                "--browser.gatherUsageStats", "false", "--server.headless", "true" if args.no_browser else "false"]
    return stcli.main()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sarcompare", description="OpenSAR Explorer: NISAR and Sentinel-1 ground motion, NISAR forest biomass and "
                                 "forest loss, and floods, over one area.")
    ap.add_argument("--debug", action="store_true", help="show full tracebacks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="search ASF and show the pairs that would be used")
    s.add_argument("config")
    s.add_argument("--max-pairs", type=int, help="image pairs per satellite (overrides the config)")
    s.add_argument("--s1-source", choices=["AUTO", "ARIA_S1_GUNW", "OPERA_DISP_S1", "HYP3", "LICSAR"],
                   help="Sentinel-1 product type")
    s.set_defaults(func=cmd_search)
    r = sub.add_parser("run", help="full workflow: search, download, compare, report")
    r.add_argument("config")
    r.add_argument("--output-dir")
    r.add_argument("--no-download", action="store_true", help="only use files already present locally")
    r.add_argument("--max-pairs", type=int, help="image pairs per satellite (overrides the config)")
    r.add_argument("--data-dir", help="folder for downloaded files (overrides the config)")
    r.add_argument("--s1-source", choices=["AUTO", "ARIA_S1_GUNW", "OPERA_DISP_S1", "HYP3", "LICSAR"],
                   help="Sentinel-1 product type")
    r.set_defaults(func=cmd_run)
    h = sub.add_parser("hyp3", help="order Sentinel-1 interferograms from ASF HyP3 for the NISAR dates")
    h.add_argument("config")
    h.add_argument("--max-pairs", type=int, help="image pairs per flight direction (overrides the config)")
    h.add_argument("--order", action="store_true", help="submit the planned jobs (uses HyP3 credits)")
    h.add_argument("--check-only", action="store_true",
                   help="ask HyP3 to check the jobs without submitting them (only if HyP3 offers this)")
    h.set_defaults(func=cmd_hyp3)
    d = sub.add_parser("demo", help="run on synthetic data (no account or download needed)")
    d.add_argument("--data-dir", default="data/demo")
    d.add_argument("--output-dir", default="outputs")
    d.set_defaults(func=cmd_demo)
    f = sub.add_parser("forest", help="forest biomass and forest loss from NISAR GCOV (Forests & Biomass module)")
    f.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    f.add_argument("--name", default="forest_area")
    f.add_argument("--start", help="first date, YYYY-MM-DD")
    f.add_argument("--end", help="last date, YYYY-MM-DD")
    f.add_argument("--direction", choices=["ASCENDING", "DESCENDING"])
    f.add_argument("--max-dates", type=int, help="images to use, spread over the period (default 8)")
    f.add_argument("--resolution-m", type=float, help="map cell size in metres (default 100)")
    f.add_argument("--drop-db", type=float, help="HV drop that counts as clearing (default 3 dB)")
    f.add_argument("--min-zone-ha", type=float, help="smallest forest-loss zone (default 2 ha)")
    f.add_argument("--gcov-dir", help="use GCOV .h5 files from this folder instead of searching ASF")
    f.add_argument("--output-dir")
    f.add_argument("--data-dir", help="demo only: where to write the synthetic files")
    f.add_argument("--demo", action="store_true", help="run on the synthetic forest (no account needed)")
    f.set_defaults(func=cmd_forest)
    fl = sub.add_parser("flood", help="floods from NISAR GCOV (Disasters module)")
    fl.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    fl.add_argument("--name", default="flood_area")
    fl.add_argument("--start", help="first date, YYYY-MM-DD")
    fl.add_argument("--end", help="last date, YYYY-MM-DD")
    fl.add_argument("--direction", choices=["ASCENDING", "DESCENDING"])
    fl.add_argument("--one-track", action="store_true", help="only the best track (quicker; an image every 12 days)")
    fl.add_argument("--max-dates", type=int, help="images to use in all, spread over tracks and period (default 60)")
    fl.add_argument("--resolution-m", type=float, help="map cell size in metres (default 20)")
    fl.add_argument("--min-zone-ha", type=float, help="smallest flood zone (default 5 ha)")
    fl.add_argument("--gcov-dir", help="use GCOV .h5 files from this folder instead of searching ASF")
    fl.add_argument("--output-dir")
    fl.add_argument("--data-dir", help="demo only: where to write the synthetic files")
    fl.add_argument("--demo", action="store_true", help="run on the synthetic floodplain (no account needed)")
    fl.set_defaults(func=cmd_flood)
    ls = sub.add_parser("landslide", help="landslide scars from NISAR GCOV (Disasters module)")
    ls.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    ls.add_argument("--name", default="landslide_area")
    ls.add_argument("--event-date", help="day of the heavy rain or earthquake, YYYY-MM-DD")
    ls.add_argument("--season", action="store_true", help="compare with the LAST images of the period, up to 15 "
                                                          "November (all of a season's slides), instead of those just "
                                                          "after the event")
    ls.add_argument("--before-days", type=int, help="look for images this many days before the event (default 75)")
    ls.add_argument("--after-days", type=int, help="...and this many days after it (default 90)")
    ls.add_argument("--max-before", type=int)
    ls.add_argument("--max-after", type=int)
    ls.add_argument("--direction", choices=["ASCENDING", "DESCENDING"])
    ls.add_argument("--resolution-m", type=float, help="map cell size in metres (default 40)")
    ls.add_argument("--min-slope-deg", type=float, help="steepest slopes only (default 15)")
    ls.add_argument("--drop-db", type=float, help="HV drop that counts (default 3 dB)")
    ls.add_argument("--min-area-ha", type=float, help="smallest scar (default 1 ha)")
    ls.add_argument("--gcov-dir", help="use GCOV .h5 files from this folder instead of searching ASF")
    ls.add_argument("--output-dir")
    ls.add_argument("--data-dir", help="demo only: where to write the synthetic files")
    ls.add_argument("--demo", action="store_true", help="run on the synthetic hills (no account needed)")
    ls.set_defaults(func=cmd_landslide)
    eq = sub.add_parser("quake", help="earthquake: ground movement, possible damage, landslides (Disasters module)")
    eq.add_argument("--usgs-id", help="USGS event id (default: the largest since --since)")
    eq.add_argument("--since", default="2026-06-01", help="search the USGS catalogue from this date")
    eq.add_argument("--min-magnitude", type=float, default=5.0)
    eq.add_argument("--lat", type=float)
    eq.add_argument("--lon", type=float)
    eq.add_argument("--date", help="manual event: date (YYYY-MM-DD) or time (ISO)")
    eq.add_argument("--magnitude", type=float)
    eq.add_argument("--depth-km", type=float)
    eq.add_argument("--place")
    eq.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                    help="area (default: a box about one rupture length around the epicentre)")
    eq.add_argument("--name", default="earthquake")
    eq.add_argument("--direction", choices=["ASCENDING", "DESCENDING"])
    eq.add_argument("--resolution-m", type=float)
    eq.add_argument("--gcov-dir")
    eq.add_argument("--gunw-dir")
    eq.add_argument("--output-dir")
    eq.add_argument("--data-dir", help="demo only: where to write the synthetic files")
    eq.add_argument("--demo", action="store_true", help="run on the synthetic earthquake (no account needed)")
    eq.set_defaults(func=cmd_quake)
    g = sub.add_parser("gui", help="open the graphical interface in your web browser")
    g.add_argument("--port", type=int, default=8501)
    g.add_argument("--no-browser", action="store_true", help="do not open a browser window automatically")
    g.set_defaults(func=cmd_gui)
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:
        if args.debug:
            raise
        msg = str(e)
        if "cmr.earthdata" in msg or "asf.alaska.edu" in msg or "ConnectionError" in type(e).__name__ \
                or "ProxyError" in type(e).__name__:
            msg = f"could not reach NASA/ASF servers ({type(e).__name__}). Check your internet connection."
        print(f"error: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
