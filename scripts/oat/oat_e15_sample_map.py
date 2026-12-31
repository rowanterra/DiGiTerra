"""E15: one-at-a-time test of the sample map of Data Exploration (PCA and t-SNE).

Purpose: check that the coordinates, the share of variance and the text of the map follow each
input that the map reads, and that the PCA values equal those of scikit-learn.
Input: a table made here from numpy seed 20261223, a
noise table from seed 20261224, and examples/penguins.csv. Test: each case changes one item
of its base case, and the results are compared with the expected responses and with scikit-learn.
Output: cases/, design.csv, values.csv, rate.csv, rate_summary.csv, env.json, NOTEBOOK.txt,
RESULT_<date>.txt.
Run: python scripts/oat/oat_e15_sample_map.py --out <folder>
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402

SEED = 20261223
NUMERIC = list("abcdef") + ["y"]
DISTANCE = "The distance between two groups and the size of a group have no meaning on a t-SNE map."


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_frame():
    rng = np.random.default_rng(SEED)
    site = np.repeat(np.arange(3), 60)
    frame = pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))
    for name, factor in (("a", 1.0), ("b", 0.5), ("d", -1.0), ("e", 0.25)):
        frame[name] += 3.0 * site * factor
    frame.insert(0, "site", [f"S{i}" for i in site])
    frame["y"] = 2 * frame.a + rng.normal(size=180)
    return frame


def noise_frame():
    rng = np.random.default_rng(SEED + 1)
    return pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))


def run(frame, **request):
    """One session: upload, the map request, and the files of the map."""
    app.config["TESTING"] = True
    request = {"colsIgnore": "all", **request}
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        data = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), "x.csv")}
        assert client.post("/upload", data=data, content_type="multipart/form-data").status_code == 200
        answer = client.post("/sample-map", json=request)
        result = answer.get_json()
        files = {}
        if answer.status_code == 200:
            names = [result["image_file"], result["coordinates_file"]]
            if result.get("pca"):
                names.append(result["pca"]["weights_file"])
            for name in names:
                files[name] = client.get(f"/download/{name}").data
    return request, answer.status_code, result, files


def values(status, result, files):
    out = {"status": status, "error": result.get("error", "")}
    if status != 200:
        return out
    coordinates = files[result["coordinates_file"]]
    out.update(
        method=result["method"],
        rows=result["rows"],
        rows_left_out=result["rows_left_out"],
        columns=result["columns"],
        constant_columns=result["constant_columns"],
        color_kind=result["color_kind"],
        seed=result["seed"],
        text=result["text"],
        coordinates_md5=hashlib.md5(coordinates).hexdigest(),
        figure_md5=hashlib.md5(files[result["image_file"]]).hexdigest(),
        explained=(result.get("pca") or {}).get("explained"),
        perplexity=(result.get("tsne") or {}).get("perplexity"),
        start=(result.get("tsne") or {}).get("start"),
    )
    return out


def cases():
    out = {}
    base = base_frame()

    def add(name, change, frame=base, **request):
        out[name] = dict(frame=frame, change=change, request=request)

    def changed(edit):
        frame = base.copy()
        edit(frame)
        return frame

    add("c000_base_a", "none", method="pca")
    add("c001_base_b", "none", method="pca")
    add(
        "c010_one_value",
        "a of file row 2 + 25",
        changed(lambda f: f.__setitem__("a", f.a + 25 * (f.index == 0))),
        method="pca",
    )
    add("c020_color_text", "color column site", method="pca", colorBy="site")
    add("c021_color_numeric", "color column y", method="pca", colorBy="y")
    add("c030_columns", "columns a, b, c alone", method="pca", colsIgnore=[1, 2, 3])
    add("c040_unit", "a times 1000", changed(lambda f: f.__setitem__("a", f.a * 1000)), method="pca")
    add("c041_shift", "b + 500", changed(lambda f: f.__setitem__("b", f.b + 500)), method="pca")
    add("c050_row_order", "rows in the reverse order", base.iloc[::-1].reset_index(drop=True), method="pca")
    add("c051_column_order", "columns in the reverse order", base[base.columns[::-1]], method="pca")
    blank = changed(lambda f: f.__setitem__("c", f.c.where(f.index != 9)))
    add("c060_blank", "c of file row 11 blank", blank, method="pca")
    add(
        "c061_blank_fill",
        "c060 and blanks filled with the mean",
        blank,
        method="pca",
        dropMissing="all",
        imputeStrategy="mean",
    )
    add("c062_constant", "column k = 7", changed(lambda f: f.__setitem__("k", 7.0)), method="pca")
    add("c070_seed", "seed 5", method="pca", seed=5)
    add("c071_perplexity", "perplexity 10", method="pca", perplexity=10)
    add("c999_base_c", "none", method="pca")
    add("t100_tsne_a", "none", method="tsne")
    add("t101_tsne_b", "none", method="tsne")
    add("t110_perplexity", "perplexity 33", method="tsne", perplexity=33)
    add("t120_seed_1", "seed 1", method="tsne", seed=1)
    add("t121_seed_1_again", "seed 1", method="tsne", seed=1)
    add("t122_seed_2", "seed 2", method="tsne", seed=2)
    add("t130_color_text", "color column site", method="tsne", colorBy="site")
    add("t140_unit", "a times 1000", changed(lambda f: f.__setitem__("a", f.a * 1000)), method="tsne")
    add("t150_perplexity_high", "perplexity 180", method="tsne", perplexity=180)
    add("t999_tsne_c", "none", method="tsne")
    return out


def standardized(frame, columns):
    from sklearn.preprocessing import StandardScaler

    return StandardScaler().fit_transform(frame[columns].to_numpy(float))


def map_measures(frame, columns, xy):
    """Trustworthiness of a map, and for a table with sites the neighbor share and the center ratio."""
    from sklearn.manifold import trustworthiness

    out = {"trustworthiness": float(trustworthiness(standardized(frame, columns), xy, n_neighbors=10))}
    if "site" in frame.columns:
        site = frame["site"].to_numpy()
        d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        np.fill_diagonal(d, np.inf)
        out["same_site_neighbor"] = float((site[d.argmin(axis=1)] == site).mean())
        centers = np.array([xy[site == s].mean(axis=0) for s in sorted(set(site))])
        between = [np.linalg.norm(centers[i] - centers[j]) for i in range(3) for j in range(i + 1, 3)]
        out["center_distance_ratio"] = float(max(between) / min(between))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-rate", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    notebook = out / "NOTEBOOK.txt"

    def note(text):
        with notebook.open("a", encoding="utf-8") as handle:
            handle.write(f"{now()} {text}\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(
        subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    )
    import sklearn
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    base = base_frame()
    base_csv = base.to_csv(index=False).encode()
    (out / "E15_base.csv").write_bytes(base_csv)
    (out / "env.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "working_tree_changed": dirty,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
                "base_md5": hashlib.md5(base_csv).hexdigest(),
            },
            indent=1,
        )
    )
    note(f"start, commit {commit}, working tree changed {dirty}")

    table = {}
    all_cases = cases()
    for name, case in all_cases.items():
        folder = out / "cases" / name
        if (folder / "done.txt").exists():
            table[name] = json.loads((folder / "values.json").read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        case["frame"].to_csv(folder / "input.csv", index=False)
        request, status, result, files = run(case["frame"], **case["request"])
        (folder / "request.json").write_text(json.dumps(request, indent=1))
        (folder / "result.json").write_text(json.dumps(result, indent=1))
        for file_name, content in files.items():
            (folder / file_name).write_bytes(content)
        table[name] = values(status, result, files)
        (folder / "values.json").write_text(json.dumps(table[name], indent=1))
        (folder / "done.txt").write_text(now())
        note(f"{name} status {status} rows {table[name].get('rows')} error {table[name]['error']!r}")

    with (out / "design.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "change", "request_fields"])
        for name, case in all_cases.items():
            writer.writerow([name, case["change"], json.dumps(case["request"])])
    keys = sorted({k for v in table.values() for k in v})
    with (out / "values.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case"] + keys)
        for name, v in table.items():
            writer.writerow(
                [name] + [json.dumps(v.get(k)) if isinstance(v.get(k), (list, dict)) else v.get(k) for k in keys]
            )

    def coordinates(name):
        v = table[name]
        prefix = "pca" if v["method"] == "pca" else "tsne"
        return pd.read_csv(out / "cases" / name / f"sample_map_{prefix}_coordinates.csv")

    def xy(name):
        return coordinates(name).iloc[:, 1:3].to_numpy(float)

    def weights(name):
        return pd.read_csv(out / "cases" / name / "sample_map_pca_weights.csv").set_index("column")

    def same(a, b, keys=("coordinates_md5", "text")):
        return all(table[a][k] == table[b][k] for k in keys)

    def close(a, b, tolerance=1e-9):
        return xy(a).shape == xy(b).shape and float(np.abs(xy(a) - xy(b)).max()) <= tolerance

    def gap(a, b):
        return float(np.abs(xy(a) - xy(b)).max()) if xy(a).shape == xy(b).shape else float("nan")

    b0 = table["c000_base_a"]
    Zs = standardized(base, NUMERIC)
    reference = PCA(n_components=2).fit(Zs)
    expected = reference.transform(Zs)
    w0 = weights("c000_base_a").loc[NUMERIC]
    signs = [np.sign(w0[f"PC{k + 1}"].to_numpy() @ reference.components_[k]) for k in range(2)]
    pca_gap = max(float(np.abs(xy("c000_base_a")[:, k] - signs[k] * expected[:, k]).max()) for k in range(2))
    weight_gap = max(
        float(np.abs(w0[f"PC{k + 1}"].to_numpy() - signs[k] * reference.components_[k]).max()) for k in range(2)
    )
    share_gap = float(np.abs(np.array(b0["explained"]) - reference.explained_variance_ratio_).max())
    percents = [f"{100 * v:.1f}%" for v in b0["explained"]]

    direct = TSNE(n_components=2, perplexity=30.0, init="pca", learning_rate="auto", random_state=0).fit_transform(Zs)
    t0 = xy("t100_tsne_a")
    width = float(np.ptp(t0, axis=0).max())
    tsne_gap = float(np.abs(t0 - direct).max()) / width
    m_t0 = map_measures(base, NUMERIC, t0)
    m_direct = map_measures(base, NUMERIC, np.asarray(direct, float))
    unit = base.copy()
    unit["a"] *= 1000
    m_unit = map_measures(unit, NUMERIC, xy("t140_unit"))
    unit_gap = gap("t100_tsne_a", "t140_unit") / width

    reverse = coordinates("c050_row_order")
    # File row r of the reversed file is the sample of file row 183 - r of the base file.
    reverse_gap = float(np.abs(reverse.iloc[::-1].iloc[:, 1:3].to_numpy(float) - xy("c000_base_a")).max())
    blank_rows = coordinates("c060_blank")["File row"].tolist()
    w_order = weights("c051_column_order").loc[NUMERIC]
    ok_tsne = [n for n, v in table.items() if n.startswith("t") and v["status"] == 200]
    ok_pca = [n for n, v in table.items() if n.startswith("c") and v["status"] == 200]

    checks = [
        (
            "each case has status 200, and t150 has status 400",
            all(v["status"] == (400 if n == "t150_perplexity_high" else 200) for n, v in table.items()),
            str({n: v["status"] for n, v in table.items() if v["status"] != 200}),
        ),
        (
            "control: the three PCA base maps are equal (coordinates file, shares, sentences)",
            same("c000_base_a", "c001_base_b", ("coordinates_md5", "text", "explained"))
            and same("c000_base_a", "c999_base_c", ("coordinates_md5", "text", "explained"))
            and weights("c000_base_a").equals(weights("c001_base_b"))
            and weights("c000_base_a").equals(weights("c999_base_c")),
            "",
        ),
        (
            "control: the three t-SNE base maps are equal (coordinates file, sentences)",
            same("t100_tsne_a", "t101_tsne_b") and same("t100_tsne_a", "t999_tsne_c"),
            "",
        ),
        (
            "negative control: one changed value changes the coordinates and the shares of variance",
            not same("c000_base_a", "c010_one_value", ("coordinates_md5",))
            and table["c010_one_value"]["explained"] != b0["explained"],
            "",
        ),
        ("PCA base: shares of variance within 1e-10 of scikit-learn", share_gap <= 1e-10, f"{share_gap:.2e}"),
        ("PCA base: coordinates within 1e-8 of scikit-learn", pca_gap <= 1e-8, f"{pca_gap:.2e}"),
        ("PCA base: weights within 1e-8 of scikit-learn", weight_gap <= 1e-8, f"{weight_gap:.2e}"),
        (
            "PCA base: the sentence states the shares rounded to one decimal",
            all(p in b0["text"][1] for p in percents),
            f"{percents} {b0['text'][1]}",
        ),
        (
            "t-SNE base: coordinates within 1e-3 of the map width of a direct scikit-learn call",
            tsne_gap <= 1e-3,
            f"gap {tsne_gap:.2e} of the width, trustworthiness {m_t0['trustworthiness']:.4f} and {m_direct['trustworthiness']:.4f}",
        ),
        (
            "c020: coordinates equal the base case, the file has site, the figure differs",
            close("c000_base_a", "c020_color_text", 0)
            and "site" in coordinates("c020_color_text").columns
            and table["c020_color_text"]["figure_md5"] != b0["figure_md5"],
            "",
        ),
        (
            "c021: y stays a map column, and the coordinates equal the base case",
            table["c021_color_numeric"]["columns"] == b0["columns"] and close("c000_base_a", "c021_color_numeric", 0),
            str(table["c021_color_numeric"]["columns"]),
        ),
        (
            "c030: 3 map columns, and the coordinates differ",
            table["c030_columns"]["columns"] == list("abc") and not close("c000_base_a", "c030_columns"),
            str(table["c030_columns"]["columns"]),
        ),
        (
            "c040: a times 1000 leaves the coordinates and shares equal within 1e-9",
            close("c000_base_a", "c040_unit")
            and np.allclose(table["c040_unit"]["explained"], b0["explained"], atol=1e-9),
            f"{gap('c000_base_a', 'c040_unit'):.2e}",
        ),
        (
            "c041: b + 500 leaves the coordinates and shares equal within 1e-9",
            close("c000_base_a", "c041_shift")
            and np.allclose(table["c041_shift"]["explained"], b0["explained"], atol=1e-9),
            f"{gap('c000_base_a', 'c041_shift'):.2e}",
        ),
        (
            "c050: each sample has its base coordinates in the reversed file within 1e-9",
            reverse_gap <= 1e-9,
            f"{reverse_gap:.2e}",
        ),
        (
            "c051: reversed columns leave the coordinates and each weight equal within 1e-9",
            close("c000_base_a", "c051_column_order")
            and float(np.abs(w_order.to_numpy() - w0.to_numpy()).max()) <= 1e-9,
            f"{gap('c000_base_a', 'c051_column_order'):.2e}",
        ),
        (
            "c060: 179 samples, file row 11 is absent, and a sentence states 1 row",
            table["c060_blank"]["rows"] == 179
            and 11 not in blank_rows
            and len(blank_rows) == 179
            and any(s.startswith("1 row is not on the map") for s in table["c060_blank"]["text"]),
            str(table["c060_blank"]["text"][-1]),
        ),
        (
            "c061: 180 samples with the mean fill",
            table["c061_blank_fill"]["rows"] == 180,
            str(table["c061_blank_fill"]["rows"]),
        ),
        (
            "c062: the column with one value leaves the coordinates equal, and a sentence names k",
            close("c000_base_a", "c062_constant")
            and table["c062_constant"]["constant_columns"] == ["k"]
            and any("one value" in s and s.endswith("map: 'k'.") for s in table["c062_constant"]["text"]),
            str(table["c062_constant"]["text"][-1]),
        ),
        ("c070: a seed leaves the PCA map equal", same("c000_base_a", "c070_seed"), ""),
        ("c071: a perplexity leaves the PCA map equal", same("c000_base_a", "c071_perplexity"), ""),
        (
            "t110: perplexity 33 changes the coordinates, and the first sentence states 33",
            not close("t100_tsne_a", "t110_perplexity", 1e-6)
            and "perplexity 33." in table["t110_perplexity"]["text"][0],
            table["t110_perplexity"]["text"][0],
        ),
        (
            "t120 equals t121, t122 differs from t120, and t120 differs from t100",
            same("t120_seed_1", "t121_seed_1_again")
            and not close("t120_seed_1", "t122_seed_2", 1e-6)
            and not close("t120_seed_1", "t100_tsne_a", 1e-6)
            and table["t120_seed_1"]["start"] == "random"
            and table["t100_tsne_a"]["start"] == "pca",
            "",
        ),
        (
            "t130: the color column leaves the coordinates equal, and the figure differs",
            close("t100_tsne_a", "t130_color_text", 0)
            and table["t130_color_text"]["figure_md5"] != table["t100_tsne_a"]["figure_md5"],
            "",
        ),
        (
            "t140: a times 1000 leaves the trustworthiness within 0.02 of t100",
            abs(m_unit["trustworthiness"] - m_t0["trustworthiness"]) <= 0.02,
            f"{m_unit['trustworthiness']:.4f} and {m_t0['trustworthiness']:.4f}",
        ),
        (
            "t150: the message names the perplexity",
            "perplexity" in table["t150_perplexity_high"]["error"],
            table["t150_perplexity_high"]["error"],
        ),
        (
            "each t-SNE map has the sentence on distance and group size, and no PCA map has the sentence",
            all(DISTANCE in table[n]["text"] for n in ok_tsne)
            and not any(DISTANCE in table[n]["text"] for n in ok_pca),
            "",
        ),
    ]

    lines = [f"E15 result, {now()}, commit {commit}, working tree changed {dirty}", ""]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += [
        "",
        f"PCA base: shares of variance {b0['explained']}, scikit-learn {reference.explained_variance_ratio_.tolist()}.",
        f"PCA base: largest differences from scikit-learn: shares {share_gap:.2e}, coordinates {pca_gap:.2e}, weights {weight_gap:.2e}.",
        f"PCA: largest coordinate differences from the base case: c040 {gap('c000_base_a', 'c040_unit'):.2e}, "
        f"c041 {gap('c000_base_a', 'c041_shift'):.2e}, c050 {reverse_gap:.2e}, "
        f"c051 {gap('c000_base_a', 'c051_column_order'):.2e}, c062 {gap('c000_base_a', 'c062_constant'):.2e}.",
        f"t-SNE base: largest difference from the direct scikit-learn call {tsne_gap:.2e} of the map width ({width:.2f}).",
        f"t-SNE base: {m_t0}.",
        f"t140 (a times 1000): largest coordinate difference from t100 {unit_gap:.2e} of the map width; {m_unit}.",
        f"t-SNE: largest coordinate difference from t100 as a share of the map width: t110 {gap('t100_tsne_a', 't110_perplexity') / width:.3f}, "
        f"t120 {gap('t100_tsne_a', 't120_seed_1') / width:.3f}, t122 {gap('t100_tsne_a', 't122_seed_2') / width:.3f}.",
    ]

    if not args.no_rate:
        rate_path = out / "rate.csv"
        fields = ["file", "perplexity", "seed", "trustworthiness", "same_site_neighbor", "center_distance_ratio"]
        done = set()
        if rate_path.exists():
            with rate_path.open(encoding="utf-8") as handle:
                done = {(r["file"], r["perplexity"], r["seed"]) for r in csv.DictReader(handle)}
        else:
            rate_path.write_text(",".join(fields) + "\n", encoding="utf-8")
        tables = {"base": (base, NUMERIC), "noise": (noise_frame(), list("abcdef"))}
        for name, (frame, columns) in tables.items():
            for perplexity in (5, 15, 30, 50):
                for seed in ("", 1, 2, 3):
                    if (name, str(perplexity), str(seed)) in done:
                        continue
                    _r, status, result, files = run(frame, method="tsne", perplexity=perplexity, seed=seed)
                    assert status == 200, result
                    points = pd.read_csv(io.BytesIO(files[result["coordinates_file"]])).iloc[:, 1:3].to_numpy(float)
                    m = map_measures(frame, columns, points)
                    with rate_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            f"{name},{perplexity},{seed},{m['trustworthiness']:.6f},"
                            f"{m.get('same_site_neighbor', '')},{m.get('center_distance_ratio', '')}\n"
                        )
        rate = pd.read_csv(rate_path)
        summary = (
            rate.groupby(["file", "perplexity"])
            .agg(
                maps=("trustworthiness", "size"),
                trust_min=("trustworthiness", "min"),
                trust_max=("trustworthiness", "max"),
                neighbor_min=("same_site_neighbor", "min"),
                ratio_min=("center_distance_ratio", "min"),
                ratio_max=("center_distance_ratio", "max"),
            )
            .reset_index()
        )
        summary.to_csv(out / "rate_summary.csv", index=False)
        centers = np.array([Zs[base.site == s].mean(axis=0) for s in ("S0", "S1", "S2")])
        true = [np.linalg.norm(centers[i] - centers[j]) for i in range(3) for j in range(i + 1, 3)]
        lines += [
            "",
            "Rate: t-SNE maps of the base file and the noise file, 4 maps for each perplexity (empty seed, seeds 1 to 3).",
            f"  Ratio of the largest to the smallest distance between site centers in the standardized columns: {max(true) / min(true):.2f}.",
        ]
        for r in summary.itertuples():
            line = f"  {r.file}, perplexity {r.perplexity}: trustworthiness {r.trust_min:.3f} to {r.trust_max:.3f}"
            if r.file == "base":
                line += f", same-site nearest neighbor at least {r.neighbor_min:.3f}, center ratio {r.ratio_min:.2f} to {r.ratio_max:.2f}"
            lines.append(line)

        examples = out / "examples"
        examples.mkdir(exist_ok=True)
        penguins = pd.read_csv(ROOT / "examples" / "penguins.csv")
        for method in ("pca", "tsne"):
            _r, status, result, files = run(penguins, method=method, colorBy="species")
            if status == 200:
                (examples / f"penguins_{method}.png").write_bytes(files[result["image_file"]])
                (examples / f"penguins_{method}.json").write_text(json.dumps(result, indent=1))

    lines += [
        "",
        "Files: design.csv, values.csv, rate.csv, rate_summary.csv, env.json, NOTEBOOK.txt, cases/<case>/, examples/.",
    ]
    text = "\n".join(lines)
    (out / f"RESULT_{now()[:10]}.txt").write_text(text + "\n", encoding="utf-8")
    passed = all(ok for _n, ok, _d in checks)
    note("finished, " + ("all checks passed" if passed else "a check failed"))
    print(text)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
