"""Offline regression tests for the retained WikiArt experiment."""
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from .evaluation import ColorEvaluator
from .wikiart_data import load_manifest, prepare_images, select_pairs
from .wikiart_sweep import build_parser, resolve_settings


def test_default_preset_and_overrides():
    config, output, images, counts, indices = resolve_settings(build_parser().parse_args([]))
    config.validate()
    assert counts == [5, 100, 500, 1000, 1500, 2000]
    assert indices == [2, 5, 8, 13, 14, 16]
    assert config.aggregations == ["min"]
    assert config.projection_kinds == ["Mix", "SMix", "B", "B1D"]
    assert config.projection_counts == [100]
    assert (config.repeats, config.warmups, config.threads) == (3, 1, 1)
    assert config.device == "cpu" and config.dtype == "float64"
    assert config.mw2_backend == "batched" and config.verify_mw2
    assert (config.max_side, config.fit_pixels, config.eval_w2_samples) == (256, 10000, 256)
    assert config.guided_filter and (config.guided_radius, config.guided_epsilon) == (10, 1e-4)
    assert output == Path("results/color_transfer/wikiart_paper_min")
    assert images == Path("data/color_transfer/wikiart")
    args = build_parser().parse_args(["--component-counts", "7", "9", "--all-pairs",
                                      "--aggregations", "min", "--projections", "17"])
    cfg, _, _, ks, ids = resolve_settings(args)
    assert cfg.aggregations == ["min"] and cfg.projection_counts == [17]
    assert ks == [7, 9] and ids == list(range(len(load_manifest()[0])))


def test_pair_manifest_and_download_cache(tmp_path):
    pairs, urls = load_manifest()
    assert len(pairs) == 19
    selected = select_pairs(pairs, [2])
    assert selected[0].source == "fuji-mountains-in-clear-weather-1831"
    with pytest.raises(ValueError):
        select_pairs(pairs, [2, 2])

    image = BytesIO()
    Image.fromarray(np.full((5, 6, 3), 123, dtype=np.uint8)).save(image, format="PNG")
    raw = image.getvalue()
    url = "https://uploads.wikiart.org/example.png"
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        if request.full_url == url:
            return BytesIO(raw)
        return BytesIO(f'<meta property="og:image" content="{url}">'.encode())

    first = prepare_images(selected, urls, tmp_path, opener=opener)
    assert len(calls) == 4
    for row in first.values():
        assert row["download_sha256"] == sha256(raw).hexdigest()
        assert row["image_url"] == url
        assert row["size"] == [6, 5]
    second = prepare_images(selected, urls, tmp_path, download=False)
    assert first == second


def test_color_evaluation_is_clipped_and_shared():
    source = np.zeros((20, 3))
    target = np.ones((20, 3))
    first = ColorEvaluator.create(source, target, samples=16, projections=9, w2_samples=8, seed=11)
    second = ColorEvaluator.create(source, target, samples=16, projections=9, w2_samples=8, seed=11)
    np.testing.assert_array_equal(first.source_indices, second.source_indices)
    np.testing.assert_array_equal(first.directions, second.directions)
    assert first.w2(source) == pytest.approx(np.sqrt(3.0))
    assert first.w2(source - 1) == first.w2(source)
    assert first.w2(target * 2) == 0.0
    assert first.sw2(target * 2) == 0.0


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_sweep_cli_and_resume(tmp_path):
    pairs, _ = load_manifest()
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    selected = select_pairs(pairs, [2])
    for i, slug in enumerate((selected[0].source, selected[0].target)):
        pixels = np.random.default_rng(i + 100).integers(0, 256, (14, 18, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image_dir / f"{slug}.png")
    output = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.color_transfer.wikiart_sweep",
               "--config", str(Path(__file__).parent / "configs" / "wikiart_shared_kernel.json"),
               "--component-counts", "2", "3", "--pair-indices", "2", "--projections", "5", "--aggregations", "avg", "min",
               "--image-dir", str(image_dir), "--output-dir", str(output), "--no-download"]
    subprocess.run(command, check=True)
    metrics = read_rows(output / "metrics.csv")
    assert len(metrics) == 18
    assert {row["method"] for row in metrics} == {"MW2", *(
        f"{prefix}LSOT-{kind}" for prefix in ("", "min-") for kind in ("Mix", "SMix", "B", "B1D"))}
    assert all(float(row["color_w2"]) >= 0 and float(row["color_sw2"]) >= 0 for row in metrics)
    assert all(float(row["guided_color_w2"]) >= 0 for row in metrics)
    assert all(float(row["marginal_l1_error"]) < 1e-8 for row in metrics)
    assert all(float(row["mw2_original_cost_abs_error"]) < 1e-8
               for row in metrics if row["method"] == "MW2")
    summary = read_rows(output / "method_k_summary.csv")
    assert len(summary) == 18
    assert all(float(row["transport_time"]) == float(row["mean_transport_ms_median"])
               for row in summary)
    assert (output / "plots/color_sw2/all_pairs.png").is_file()
    assert (output / "plots/guided_color_sw2/all_pairs.png").is_file()
    assert len(list(output.rglob("*_plan.npz"))) == 18
    assert json.loads((output / "sweep_config.json").read_text())["completed_component_counts"] == [2, 3]
    markers = sorted(output.rglob("run_complete.json"))
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in markers]
    subprocess.run([*command, "--no-plots"], check=True)
    assert before == [(p.read_bytes(), p.stat().st_mtime_ns) for p in markers]
    assert read_rows(output / "metrics.csv") == metrics
