import numpy as np
import pytest

from src.eval import figures as F
from src.eval.aggregate import load_curves, load_eval, load_train_episodes, per_run
from tests.synth import write_synthetic_results


@pytest.fixture(scope="module")
def data(tmp_path_factory, cfg):
    root = tmp_path_factory.mktemp("results")
    write_synthetic_results(root, "smoke", cfg, exps=["E1", "E2", "E5"], seed_sets=("final",),
                            values=lambda k: {"interventions": 4 if k["shield_test"] else 0})
    return (per_run(load_eval(root, "smoke"), cfg), load_curves(root, "smoke"),
            load_train_episodes(root, "smoke"))


def written(out, name):
    return (out / f"{name}.png").stat().st_size > 0 and (out / f"{name}.pdf").stat().st_size > 0


def test_caption_and_colors():
    assert F.caption(5) == "IQM over 5 seeds, 95% percentile-bootstrap CI"
    assert set(F.ALGO_COLORS) == {"ddqn", "ppo"}


def test_f0(tmp_path):
    assert "Shield" in " ".join(F.f0(tmp_path)["box"]) and written(tmp_path, "F0")


def test_f1(data, tmp_path):
    _, curves, episodes = data
    df = F.f1(curves, episodes, tmp_path)
    assert set(df["panel"]) == {"train_return", "eval_collision_rate", "eval_mean_speed"}
    assert set(df["algo"]) == {"ddqn", "ppo"} and (df["n"] == 2).all()
    assert len(df[df["panel"] == "eval_mean_speed"]) == 2 * 3 and written(tmp_path, "F1")


def test_f2_to_f8_shapes(data, cfg, tmp_path):
    runs = data[0]
    two = F.f2(runs, cfg, tmp_path)
    assert len(two) == 2 * 8 and set(two["n"]) == {1, 2}
    assert len(F.f3(runs, cfg, tmp_path)) == 4 * 8
    four = F.f4(runs, cfg, tmp_path)
    assert len(four) == (8 + 1) * 3 and set(four.loc[four["kind"] == "baseline", "algo"]) == {"slower"}
    assert len(F.f5(runs, cfg, tmp_path)) == 2 * 2 * 3 * 2 * 3
    six = F.f6(runs, cfg, tmp_path)
    assert len(six) == 8 * 3 and (six["iqm"] == 10.0).all()
    seven = F.f7(runs, cfg, tmp_path)
    assert len(seven) == 2 * 3 * 3 * 2
    assert set(seven.loc[seven["algo"] == "ppo", "parameter"]) == {"lr", "gamma", "clip"}
    eight = F.f8(runs, cfg, tmp_path)
    assert len(eight) == 8 * 5 and np.allclose(eight.groupby(["algo", "reward"])["share"].sum(), 1.0)
    assert all(written(tmp_path, f"F{i}") for i in range(2, 9))


@pytest.mark.parametrize("name", ["f6", "f8"])
def test_bar_tick_labels_do_not_overlap(data, cfg, tmp_path, monkeypatch, name):
    figs = []
    monkeypatch.setattr(F, "save", lambda fig, out_dir, fig_name: figs.append(fig))
    getattr(F, name)(data[0], cfg, tmp_path)
    fig = figs[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        boxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_text()]
        assert all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:])), f"{name}: x tick labels overlap"
    F.plt.close(fig)


@pytest.mark.parametrize("name", ["f2", "f3"])
def test_point_labels_stay_inside_and_cover_no_other_label_marker_or_legend(data, cfg, tmp_path, monkeypatch, name):
    """In the synthetic results every reward lands on the same point, the worst case for labels."""
    from matplotlib.text import Annotation, Text

    figs = []
    monkeypatch.setattr(F, "save", lambda fig, out_dir, fig_name: figs.append(fig))
    plotted = getattr(F, name)(data[0], cfg, tmp_path)
    fig = figs[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marker = 4 * fig.dpi / 72
    labelled = 0
    for ax in fig.axes:
        labels = [t for t in ax.texts if isinstance(t, Annotation) and t.get_text()]
        boxes = [Text.get_window_extent(t, renderer) for t in labels]
        points = ax.transData.transform([t.xy for t in labels]) if labels else []
        legend = ax.get_legend()
        frame = ax.bbox
        for i, box in enumerate(boxes):
            assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1, \
                f"{name}: label {labels[i].get_text()!r} leaves its panel"
            assert not any(box.overlaps(other) for other in boxes[i + 1:]), f"{name}: two labels overlap"
            assert not any(box.padded(marker).contains(x, y) for x, y in points), f"{name}: a label covers a marker"
            if legend is not None:
                assert not box.overlaps(legend.get_window_extent(renderer)), f"{name}: a label covers the legend"
        labelled += len(labels)
    assert labelled == len(plotted)
    F.plt.close(fig)


def test_f5_shares_the_rate_axis_and_shows_every_point(data, cfg, tmp_path, monkeypatch):
    """The limits were once frozen on the first panel, which hid the higher rates of the second."""
    figs = []
    monkeypatch.setattr(F, "save", lambda fig, out_dir, name: figs.append(fig))
    runs = data[0].copy()
    runs["collision_rate"] = runs["algo"].map({"ddqn": 0.1, "ppo": 0.9}).fillna(0.0)
    F.f5(runs, cfg, tmp_path)
    left, right = figs[0].axes[:2]
    assert left.get_ylim() == right.get_ylim() and left.get_ylim()[1] > 0.9
    F.plt.close(figs[0])


def test_missing_data_gives_an_empty_frame_and_no_file(data, cfg, tmp_path):
    runs = data[0]
    only_default = runs[runs["variant"] == "default"]
    assert F.f7(only_default, cfg, tmp_path).empty and not (tmp_path / "F7.png").exists()
    assert F.f2(runs.iloc[0:0], cfg, tmp_path).empty and not (tmp_path / "F2.png").exists()
