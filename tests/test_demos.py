# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""The five demos: what was hidden, what the app finds, and what the Demos pages (app and website) say about it."""

import re
from pathlib import Path

import pytest

from sarcompare.demos import DEMOS, run_demo

ROOT = Path(__file__).parents[1]
FALSE_ALARM = "Places that do not move"  # noise in the ground-motion demo; shown as wrong on purpose


@pytest.fixture(scope="module", params=list(DEMOS))
def demo(request, tmp_path_factory):
    result = run_demo(request.param, str(tmp_path_factory.mktemp(request.param)))
    return request.param, DEMOS[request.param].check(result)


def numbers(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"(?<![\d.-])\d+(?![\d.-])", text)]


def website_rows(key: str) -> list[tuple[int, int]]:
    page = (ROOT / "site" / "demos.html").read_text(encoding="utf-8")
    block = page.split(f'key: "{key}"')[1].split("calm:")[0].split("},")[0]
    return [(int(a), int(b)) for a, b in re.findall(r'", (\d+), (\d+)\]', block)]


def test_the_app_finds_what_was_hidden(demo):
    key, checks = demo
    wrong = [c.what for c in checks if not c.ok]
    assert wrong == ([FALSE_ALARM] if key == "motion" else []), checks


def test_the_website_shows_the_same_numbers(demo):
    key, checks = demo
    pairs = [(numbers(c.hidden), numbers(c.found)) for c in checks if numbers(c.hidden)]
    if key == "landslide":  # the page adds the two smaller slides together
        pairs[1] = ([sum(pairs[1][0])], [sum(pairs[1][1])])
    assert website_rows(key) == [(h[0], f[0]) for h, f in pairs]


def test_every_demo_has_its_picture_and_a_real_counterpart():
    from sarcompare.gui import MODULES

    for d in DEMOS.values():
        assert d.page in MODULES
        for folder in ("static/img", "site/assets/img"):
            assert (ROOT / folder / f"demo_{d.key}.webp").is_file()


def _demos_page():
    from sarcompare.gui_demos import page_demos

    page_demos()


@pytest.mark.parametrize("key", list(DEMOS))
def test_demos_page_runs_and_checks_itself(key):
    """Every demo through the page itself, as a visitor runs it: the run, the checks and the normal results page."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_demos_page, default_timeout=300)
    at.query_params["demo"] = key  # the website's links: /demos?demo=landslide
    at.run()
    assert not at.exception, at.exception
    assert any(DEMOS[key].name in m.value for m in at.markdown)
    at.button(key="demo_run").click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    right, of = map(int, re.search(r"Did it find them\? (\d+) of (\d+) right", text).groups())
    assert of - right == (1 if key == "motion" else 0)  # see FALSE_ALARM
    figures = {m.label: m.value for m in at.metric}  # the normal results page follows
    assert figures
    if key == "landslide":
        assert "Look-alikes" in text and figures["Possible scars"] == "3"
    if key == "flood":
        assert figures["Flood on 30 Jul"] == "75.8 km²"


def test_tool_pages_have_no_demo_mode():
    from streamlit.testing.v1 import AppTest

    def page():
        from sarcompare.gui import page_explore

        page_explore()

    at = AppTest.from_function(page, default_timeout=60)
    at.run()
    assert not at.exception
    assert not any("demo" in o.lower() for r in at.radio for o in r.options)
    at.toggle(key="gm_local").set_value(True).run()  # on your own computer: files already downloaded
    assert not at.exception and any("NISAR GUNW" in t.label for t in at.text_input)
    at.button[0].click()
    next(b for b in at.button if b.label == "▶ Run analysis").click().run()
    assert any("choose an area" in w.value for w in at.warning)
