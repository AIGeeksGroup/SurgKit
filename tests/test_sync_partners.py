"""The README's partner logos are generated from the website: check the generator and its output."""

import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def sync():
    path = os.path.join(ROOT, "tools", "sync_partners.py")
    if not os.path.exists(path):
        pytest.skip("not a source checkout")
    spec = importlib.util.spec_from_file_location("sync_partners", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PAGE = """<style>
.wrap{width:min(1200px,90%);margin:auto}
.logos{display:flex;flex-wrap:wrap;justify-content:center;gap:34px 26px}
.logos a{flex:none;width:calc((100% - 182px)/8 - .1px);height:84px}
.logos img{display:block;height:74px;width:auto;max-width:100%}.logos img.wide{height:34px}
@media(max-width:610px){.logos img{height:56px}.logos img.wide{height:28px}}
</style>
<div class="logos">
<a href="https://a.example/" target="_blank"><img src="assets/partners/round.svg" alt="A &amp; B University"></a>
<a href="https://b.example/" target="_blank"><img class="wide" src="assets/partners/long.svg" alt="Long Institute"></a>
</div>"""
ROUND = '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="50px" height="50px"><circle r="9"/></svg>'
LONG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 100" id="x"><rect width="9" height="9"/></svg>'


@pytest.fixture
def site(tmp_path):
    (tmp_path / "assets" / "partners").mkdir(parents=True)
    (tmp_path / "index.html").write_text(PAGE)
    (tmp_path / "assets" / "partners" / "round.svg").write_text(ROUND)
    (tmp_path / "assets" / "partners" / "long.svg").write_text(LONG)
    return str(tmp_path)


def test_cells_reproduce_the_websites_sizes(sync, site):
    files, block = sync.build(site)
    assert sorted(files) == ["long.svg", "round.svg"]
    for text in files.values():
        assert text.startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 153.25 118">')
    # 74 px high and as wide as it is high, centred in the cell
    assert 'x="39.62" y="22.00" width="74.00" height="74.00" viewBox="0 0 50 50"' in files["round.svg"]
    assert "<circle" in files["round.svg"] and "<?xml" not in files["round.svg"]
    # 34 px high would be 340 wide: limited to the cell's 127.25, as max-width does on the website
    assert 'x="13.00" y="42.00" width="127.25" height="34.00" viewBox="0 0 1000 100"' in files["long.svg"]
    assert ' id="x"' in files["long.svg"]
    assert block.count("<img ") == 2 and 'width="12.4%"' in block
    assert 'href="https://a.example/"' in block and 'alt="A &amp; B University"' in block
    assert not re.search(r"</a>\s", block), "white space between the logos would break the rows"


def test_the_block_is_inserted_once_and_then_replaced(sync, site):
    _, block = sync.build(site)
    readme = "# Title\n\nintro\n\n\n## Highlighted Works\n\nrest\n"
    first = sync.with_block(readme, block)
    assert first.index("asset/partners/round.svg") < first.index("## Highlighted Works")
    assert "## Partners" not in first  # the logos follow the introduction without a heading
    assert sync.with_block(first, block) == first
    assert sync.with_block(first.replace("Long Institute", "Old name"), block) == first


def test_a_changed_page_is_an_error_not_a_guess(sync, site):
    with open(os.path.join(site, "index.html"), "w") as handle:
        handle.write(PAGE.replace("/8 - .1px", " / 8"))
    with pytest.raises(SystemExit, match="cannot find the number of columns"):
        sync.build(site)


def test_readme_logos_exist_and_nothing_is_left_over(sync):
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    block = readme.split(sync.START, 1)[1].split(sync.END, 1)[0]
    used = re.findall(r'src="asset/partners/([^"]+)"', block)
    assert used and len(used) == len(set(used))
    assert sorted(used) == sorted(os.listdir(os.path.join(ROOT, "asset", "partners")))
