"""The website: its links lead somewhere, and its samples are the ones in the folders."""

import os
import re

import pytest

import app as flask_app

FRONT = flask_app.frontend_dir
PAGES = ["404.html", "index.html", "legal.html"]
SAMPLES = {
    kind: {n.removesuffix(".txt") for n in os.listdir(os.path.join(flask_app.SAMPLES_DIR, kind))} for kind in ("seizure", "normal")
}


def text(page):
    with open(os.path.join(FRONT, page), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("page", PAGES)
def test_links(page):
    ids = {p: set(re.findall(r'\bid="([^"]+)"', text(p))) for p in PAGES}
    ids["index.html"] |= SAMPLES["seizure"] | SAMPLES["normal"]  # index.html#S022 opens that sample
    links = re.findall(r'(?:href|src)="([^"]+)"', text(page))
    assert len(links) > 30
    for link in links:
        if link.startswith("https://"):
            continue
        file, _, anchor = link.partition("#")
        file = file.partition("?")[0]
        target = "index.html" if file == "./" else file or page
        assert os.path.exists(os.path.join(FRONT, target)), link
        assert not anchor or anchor in ids[target], link


@pytest.mark.parametrize("page", PAGES)
def test_menu_buttons_open_something(page):
    html = text(page)
    opens = re.findall(r'aria-controls="([^"]+)"', html)
    assert len(opens) == 3
    for name in opens:
        assert f'id="{name}"' in html, name


def test_every_sample_has_its_box():
    boxes = re.findall(r'data-name="(\w+)".*?<span class="ribbon[^"]*">([^<]+)</span>', text("index.html"))
    assert dict(boxes) == {n: "During a seizure" for n in SAMPLES["seizure"]} | {n: "No seizure" for n in SAMPLES["normal"]}


def test_old_links_to_the_tool_go_on():
    assert 'location.replace("./" + location.hash)' in text("check.html")
