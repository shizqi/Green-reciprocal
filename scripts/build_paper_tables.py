"""Check or rebuild both paper tables from the bundled numerical records.

Captions, grouping and layout come from the supplied LaTeX templates. Every
numeric cell and bolded comparison is recomputed from archived metrics.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

from summarize_benchmark import summarize

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("G3R", "GR")


def paired_cells(values, scale, decimals, maximize=False, integer_100=False):
    quantum = Decimal(1).scaleb(-decimals)
    rounded = [(Decimal(str(v)) * scale).quantize(quantum, rounding=ROUND_HALF_EVEN) for v in values]
    best = max(rounded) if maximize else min(rounded)
    result = []
    for value in rounded:
        text = "100" if integer_100 and value == 100 else format(value, f".{decimals}f")
        result.append(r"\textbf{" + text + "}" if value == best else text)
    return result


def analytic_table(template):
    with (ROOT/"benchmarks/analytic_per_configuration.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["configuration"], r["method"]): r for r in rows}
    if len(rows) != len(lookup) or len(rows) != 18 or {r["method"] for r in rows} != set(METHODS):
        raise ValueError("Expected 18 distinct analytic method/configuration pairs")
    if any(r["orientation_status"] != "ok" or r["surface_status"] != "ok"
           or int(r["points"]) != 50000 or int(r["seed"]) != 1606
           or int(r["samples_per_direction"]) != 200000 for r in rows):
        raise ValueError("Unexpected analytic protocol/status")
    if not all(label in template for label in (r"10^4\mathrm{CD}/D", r"10^4\mathrm{HD}_K/D")):
        raise ValueError("Table 1 display scales do not match this builder")
    seen, lines, body = set(), [], False
    for line in template.splitlines():
        if line == r"\midrule":
            body = True
        if body and "&" in line and line.rstrip().endswith(r"\\"):
            cells = [v.strip() for v in line.strip()[:-2].split("&")]
            if len(cells) != 9 or cells[0] in seen:
                raise ValueError("Unexpected analytic table row")
            name = cells[0]
            seen.add(name)
            records = [lookup[(name, method)] for method in METHODS]
            result = [name]
            for metric, scale, decimals, maximize in (("pco", 1, 3, True), ("mean_deg", 1, 2, False),
                                                       ("CD_over_D", 10000, 2, False), ("HD_K_over_D", 10000, 2, False)):
                result.extend(paired_cells([r[metric] for r in records], scale, decimals,
                                           maximize, integer_100=(metric == "pco")))
            line = " & ".join(result) + " " + r"\\"
        lines.append(line)
    if len(seen) != 9 or seen != {r["configuration"] for r in rows}:
        raise ValueError("Missing analytic configurations")
    return "\n".join(lines) + "\n"


def main_table(template, summaries):
    lookup = {(r["dataset"], r["method"]): r for r in summaries if r["condition"] == "clean"}
    seen, lines, body, metric = set(), [], False, None
    for line in template.splitlines():
        if line == r"\midrule":
            body = True
        if body and "&" in line and line.rstrip().endswith(r"\\"):
            cells = [v.strip() for v in line.strip()[:-2].split("&")]
            if len(cells) != 4:
                raise ValueError("Unexpected main table row")
            if "PCO" in cells[0]:
                metric, scale, decimals, maximize = "pco_mean", 1, 2, True
            elif r"10^3\mathrm{CD}/D" in cells[0]:
                metric, scale, decimals, maximize = "v2_CD_over_D_mean", 1000, 3, False
            elif r"10^3\mathrm{HD}_K/D" in cells[0]:
                metric, scale, decimals, maximize = "HD_K_over_D_mean", 1000, 3, False
            elif cells[0]:
                raise ValueError("Unexpected metric header")
            name = cells[1].split(" ($n=")[0]
            dataset = "ALL_MODEL_WEIGHTED" if name == "All" else name
            key = (dataset, metric)
            if metric is None or key in seen:
                raise ValueError("Invalid or repeated main table group")
            seen.add(key)
            values = [lookup[(dataset, method)][metric] for method in METHODS]
            line = " & ".join(cells[:2] + paired_cells(values, scale, decimals, maximize)) + " " + r"\\"
        lines.append(line)
    if len(seen) != 12:
        raise ValueError("Expected 12 main table data rows")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Verify existing tables (default)")
    group.add_argument("--write", action="store_true", help="Replace table numbers, retaining captions/layout")
    args = parser.parse_args()
    summaries = summarize(ROOT/"benchmarks")  # Includes source-hash and cohort checks.
    folder = ROOT/"paper/latex/tables"
    for name, render in (("analytic_surfaces.tex", analytic_table),
                         ("empirical_clean.tex", lambda text: main_table(text, summaries))):
        path = folder/name
        old = path.read_text()
        new = render(old)
        if args.write:
            path.write_text(new)
        elif old != new:
            raise ValueError("Displayed values or bolding differ from archived metrics: " + name)
    print("Verified Table 1 (72 values) and Table 2 (24 values), including scales, precision and bolding.")


if __name__ == "__main__":
    main()
