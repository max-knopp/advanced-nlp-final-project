import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from selection_rules import SINGLE_PATH, at_quantile, match_quantile, min_length, select

LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800, 900]


def paths(lengths=LENGTHS):
    return [{"token_count": n, "rationale": str(n)} for n in lengths]


def lengths(selected):
    return [p["token_count"] for p in selected]


def test_adaptive():
    assert [at_quantile(paths(), d)["token_count"] for d in (0, 0.25, 0.5, 1)] == [100, 300, 500, 900]


def test_min_length():
    assert [min_length(paths(), d)["token_count"] for d in (0, 0.5, 0.9)] == [100, 300, 500]


def test_length_matched_has_adaptive_mean():
    pools, ds = [paths(), paths([100, 300]), paths([50, 60, 70, 80])], [0.5, 0, 1 / 3]
    q = match_quantile(pools, ds)
    assert sum(at_quantile(p, q)["token_count"] for p in pools) == sum(
        at_quantile(p, d)["token_count"] for p, d in zip(pools, ds))


def test_single_path_rules():
    usable, counts = {"0": paths(), "1": paths([420])}, {"0": (8, 16), "1": (2, 16)}
    for rule in SINGLE_PATH:
        selected = select(usable, counts, rule)
        assert lengths(selected["1"]) == [420] and selected["0"][0] in paths()
    assert lengths(select(usable, counts, "shortest")["0"]) == [100]
    assert lengths(select(usable, counts, "longest")["0"]) == [900]


def test_shortest4():
    selected = select({"0": paths(), "1": paths([300, 100])}, {"0": (8, 16), "1": (16, 16)}, "shortest4")
    assert lengths(selected["0"]) == [100, 200, 300, 400] and lengths(selected["1"]) == [100, 300]


def test_hard_k():
    selected = select({str(i): paths() for i in range(4)}, {"0": (16, 16), "1": (16, 16), "2": (16, 16), "3": (2, 16)},
                      "hard_k")
    assert [len(selected[i]) for i in "012"] == [1, 1, 1]
    assert 4 < len(selected["3"]) <= 13


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
