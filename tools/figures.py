#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Reduce results/ to plots/dat/ and draw figures into plots/ (plus Markdown
tables in plots/tables/NAME.md for every figure except shared keys).

    figures.py [EXPERIMENT ...] [-g GROUP ...]
                    default: every configured experiment, every group

-g/--group (repeatable) redraws only those GROUPS' figures and tables for the
chosen experiments, leaving the other groups' figures in place; the shared
.dat files of the experiments drawn are still rewritten from results/.
figures.py vary_users -g SLICE redraws the SLICE figures over |U|. Run from
the repo root holding results/ and plots/ with TeX Live's `pdfcrop` on PATH.

Data and figure naming:
  * Query/phase times are means over each configuration's newest run
    (warm-up excluded by the driver), scaled to experiments.TIME_UNIT; a
    configuration whose newest run is incomplete is left out, with a note,
    until run.py runs it again.
  * Outputs follow plots/GROUP-EXPERIMENT-KIND-DATASET.pdf (grouped by GROUP),
    matching experiments.FIGURES (full kind definitions in experiments.py).
    DATASET names the source and what the figure holds: |F| and |U| over k
    (USA_f1000_u1000000), |F| and k over |U| (USA_f1000_k10), and the held
    |U|, a count or all, and k over |F| (USA_u1000000_k10); for example
    SLICE-vary_k-time-USA_f1000_u1000000.pdf. The settings figures are
    GROUP-settings-KIND-DATASET_kK.pdf, one per setting of SETTINGS, and the
    poi experiment's GROUP-poi-control-USA_uU_kK.pdf. The kinds:
      time, speedup         query time, and speedup: the unpruned
                            baseline's time over each method's
      breakdown             each pruner's mean |U| shares and its answer
                            share: its accepts summed over the queries over
                            exact InfZone's, so a query with a small answer
                            cannot dominate; in users per answer user, the
                            unconfirmed answers lighter at the bar's foot
                            (their value below the axis), the non-answers
                            solid above
      phases, total, stacked  SETTINGS bars in ascending total time
      split, paired         per-phase bars ordered by default-point total time
      control               POI (solid) vs. random control (lighter) at
                            DEFAULT_K
      verify, filter (+ _speedup)  bulk-loaded (solid) vs. pointer R*-tree;
                            _speedup is the pointer tree's time over the
                            bulk-loaded tree's
      build_time, size      user_index (rknn-index-stats -u)
      cone (memory, build_time, time, speedup)  all CONE configs together;
                            speedup is the default's time over each config's;
                            peak_bytes is written to plots/dat/cone/ only

Keys and cropping:
  * Half-column line figures place keys inside via place_key() (or beside on a
    widened canvas); TEST_GROUPS stay outside on a smaller-font canvas. The
    keys of split, paired, control, speedup and breakdown figures sit above
    unless KEY_OVERRIDES places them inside (plots/barkey.gp); phases and
    stacked figures put theirs inside, and total figures have none.
  * Every figure is cropped with 1 pt margin (pdfcrop). SHARED_KEYS omits
    member keys and draws plots/key-NAME.pdf as wide as its widest cropped
    row (height cropped) so scaled text matches its member figures.
"""
import argparse
import collections
import concurrent.futures
import csv
import glob
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile

from experiments import (COLORS, CONE, CONE_DEFAULT, CONE_METHOD, CONE_STRUCTURE, DEFAULT_F, DEFAULT_K,
                         DEFAULT_U, FIGURES, FILTER_METHOD, GROUPS, MARKERS, MEASURES, METHODS, index_structures,
                         KEY_OVERRIDES, PALETTE, PRUNERS, SHAPES, SHARED_KEYS, STYLE, TEST_GROUPS, TEXTURES, TIME_UNIT, TITLES, check_tables, users_name, cone_name, label,
                         methods_for, poi_pairs, pruner_of, tree_tag, trees, user_index_tree)
from run import breakdown_files, complete, newest_runs, read_breakdown, stem

XLAB = {"k": "k", "n_facilities": "|F|", "n_users": "|U|"}
TABLE_XLAB = {"k": "k", "n_facilities": "Facilities", "n_users": "Users"}
XLAB_TO_TABLE = {"k": "k", "|F|": "Facilities", "|U|": "Users"}
BREAKDOWN_X = XLAB    # a bar figure's group labels
UNIT, PER_SECOND = TIME_UNIT    # a time's unit in the figures, and how many make a second


def pick(names, listed, cycle):
    """-> a value per name of one figure: its entry in listed, or else the
    next value of cycle that no listed name of this figure has taken."""
    fixed = {n: listed[n] for n in names if n in listed}
    free = [v for v in cycle if v not in fixed.values()] or list(cycle)
    out, i = [], 0
    for n in names:
        if n in fixed:
            out.append(fixed[n])
        else:
            out.append(free[i % len(free)])
            i += 1
    return out


def looks(names):
    """-> (colours, markers, textures) space-joined strings per name
    (experiments.py COLORS/MARKERS/PALETTE/SHAPES/TEXTURES). Refuses any
    figure where two entries share both colour and marker/texture."""
    colors, markers = pick(names, COLORS, PALETTE), pick(names, MARKERS, SHAPES)
    same = collections.defaultdict(list)
    for n, c, p in zip(names, colors, markers):
        same[(c, p)].append(n)
    alike = [" and ".join(ns) for ns in same.values() if len(ns) > 1]
    if alike:
        raise SystemExit(f"a figure would draw {'; '.join(alike)} with the same colour and marker: give one a COLORS "
                         f"or MARKERS entry that sets it apart")
    return " ".join(colors), " ".join(str(p) for p in markers), \
        " ".join(str(TEXTURES[SHAPES.index(p)]) for p in markers)


def axis(run, row):
    """-> (curve, x value): the dataset/figure a row belongs to, and its x.
    A pointer R*-tree puts the row on a curve of its own (tree_tag)."""
    x = run["x"]
    src = row["facilities"].split("_fac_")[0]
    f, u, k = row["n_facilities"], row["n_users"], row["k"]
    tag = tree_tag(row["facilities"].endswith("_ptr"), row["users"].endswith("_ptr"))
    if x == "k":
        return f"{src}_f{f}_u{u}{tag}", int(k)
    if x == "n_facilities":
        # Named by the |U| the run holds, not by the users' count: with ALL,
        # the users are the vertices the facilities leave, a different count
        # at each |F|.
        return f"{src}_u{users_name(run['u'])}_k{k}{tag}", int(f)
    return f"{src}_f{f}_k{k}{tag}", int(u)


def number(text):
    return float(text) if text else math.nan


NOTED = []   # the notes printed, in order: each once, though two kinds of figure read one CSV


def note(text):
    """Print what a figure lacks or leaves out, once; main repeats them all
    at the end, where they are not lost among the figures' lines."""
    if text not in NOTED:
        NOTED.append(text)
        print(f"note: {text}")


def means(path, run, columns, kind):
    """-> {curve: {x: {(method, column): mean}}} over each configuration's
    newest run (run.newest_runs) on its method's trees (experiments.trees),
    left out with a note where that run is incomplete (run.complete). Rows
    on other files are skipped with a note; two configurations of one
    method at one point are refused."""
    table = collections.defaultdict(lambda: collections.defaultdict(dict))
    specs = {(m, *map(stem, trees(s, m))): s for s in run["datasets"] for m in METHODS}
    found = newest_runs(path)
    for method, fac, usr in sorted(set(found) - set(specs)):
        note(f"{path}: rows of {method} on {fac} and {usr}, not its trees of any dataset of this run; not read")
    name = os.path.basename(path).removesuffix(".csv").removesuffix("_phases")
    for spec in run["datasets"]:
        for method in methods_for(run, kind):
            if not complete(found.get((method, *map(stem, trees(spec, method))), []), run["ks"], kind == "phases"):
                note(f"{path}: {method} on {label(spec)} has no complete run; left out (run.py {name} {kind} "
                     f"measures it)")
    for (method, fac, usr), rows in found.items():
        if (method, fac, usr) not in specs or not complete(rows, run["ks"], kind == "phases"):
            continue
        points = collections.defaultdict(list)
        for r in rows:
            points[axis(run, r)].append(r)
        for (curve, x), rs in points.items():
            for c in columns:
                if (method, c) in table[curve][x]:
                    raise SystemExit(f"{path}: {method} has two configurations at {curve}, {run['x']} = {x:g}, one "
                                     f"of them {fac} and {usr}; move the rows of the one not wanted out of the CSV")
                table[curve][x][(method, c)] = statistics.fmean(number(r[c]) for r in rs)
    return table


def write_dat(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for row in rows:
            f.write(" ".join(v if isinstance(v, str) else "NaN" if v is None or math.isnan(v) else f"{v:.9g}"
                             for v in row) + "\n")
    print(f"wrote {path}")


def fmt_x(v):
    """-> an axis value formatted for a Markdown table (integers with commas)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, (int, float)) and float(v).is_integer():
        return f"{int(round(v)):,}"
    return f"{v:g}"


def fmt_val(v):
    """-> a scaled metric value formatted for a Markdown table without
    scientific notation: 2 decimals, or 3 significant figures where that
    takes more, counted on the value as it rounds (0.9997 is 1.00, not
    1.000)."""
    if v is None or math.isnan(v):
        return "—"
    if v == 0:
        return "0"
    decimals = max(2, 2 - math.floor(math.log10(float(f"{abs(v):.3g}"))))
    return f"{v:,.{decimals}f}"


def scaled(v, scale):
    return None if v is None or math.isnan(v) else v * scale


def write_table(out, subtitle, header, rows, align=None):
    """Write an aligned Markdown table for figure `out` to plots/tables/<name>.md."""
    name = os.path.basename(out).removesuffix(".pdf")
    path = f"plots/tables/{name}.md"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    esc = lambda s: str(s).replace("|", "\\|")
    hdr = [esc(h) for h in header]
    body = [[esc(c) for c in r] for r in rows]
    align = align or ["r"] * len(hdr)
    widths = [max([3, len(hdr[i])] + [len(r[i]) for r in body]) for i in range(len(hdr))]

    def fmt_row(cells):
        return "| " + " | ".join(
            cells[i].ljust(widths[i]) if align[i] == "l" else cells[i].rjust(widths[i])
            for i in range(len(cells))
        ) + " |"

    sep = "| " + " | ".join(
        ":" + "-" * (widths[i] - 1) if align[i] == "l" else "-" * (widths[i] - 1) + ":"
        for i in range(len(widths))
    ) + " |"

    with open(path, "w") as f:
        f.write(f"# {name} — {subtitle}\n\n")
        f.write(fmt_row(hdr) + "\n")
        f.write(sep + "\n")
        for r in body:
            f.write(fmt_row(r) + "\n")


def write_line_table(dat, out, names, keys, options):
    """Write the aligned Markdown table for a line figure drawn by lines()."""
    scale = options["scale"]
    x_col = XLAB_TO_TABLE.get(options.get("xlab", ""), options.get("xlab", "x"))
    subtitle = options["ylab"]
    if options.get("one"):
        subtitle += f" (baseline: {options['one']} = 1)"
    main_cols = read_columns(dat, names)
    xs = [x for x, _ in next(iter(main_cols.values()), [])]
    main_map = {n: dict(pts) for n, pts in main_cols.items()}
    if options.get("ref"):
        ref_cols = read_columns(options["ref"], names)
        ref_map = {n: dict(pts) for n, pts in ref_cols.items()}
        xs = sorted(set(xs) | {x for pts in ref_cols.values() for x, _ in pts})
        mainlab = options.get("mainlab", "main")
        reflab = options.get("reflab", "reference")
        header = [x_col] + [lbl for k in keys
                            for lbl in (f"{TITLES.get(k, k)} ({mainlab})", f"{TITLES.get(k, k)} ({reflab})")]
        rows = [[fmt_x(x)] + [val for n in names for val in (
            fmt_val(scaled(main_map[n].get(x), scale)),
            fmt_val(scaled(ref_map[n].get(x), scale)),
        )] for x in xs]
    else:
        header = [x_col] + [TITLES.get(k, k) for k in keys]
        rows = [[fmt_x(x)] + [fmt_val(scaled(main_map[n].get(x), scale)) for n in names] for x in xs]
    write_table(out, subtitle, header, rows)


DRAWN = set()   # every figure this process writes, so that no two share a name
# plots/dat/<run><this>/: .dat folders for non-cone runs' figures.
DAT_FOLDERS = ("", "_speedup", "_breakdown", "_phases", "_total", "_stacked", "_control", "_verify", "_filter")


def run_gnuplot(script, values):
    """Run plots/<script>.gp with values assigned. gnuplot only warns, and
    exits 0, when a file or a named column is missing, and draws the figure
    without it; a clean run prints nothing, so any output stops."""
    assigns = "; ".join(f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}" for k, v in values.items())
    done = subprocess.run(["gnuplot", "-e", assigns, f"plots/{script}.gp"], stderr=subprocess.PIPE, text=True)
    if done.returncode != 0 or done.stderr.strip():
        if os.path.exists(values["out"]):
            os.remove(values["out"])
        raise SystemExit(f"gnuplot, drawing {values['out']}:\n{done.stderr}")


def claim(out):
    """Register a figure's name: no two may share one."""
    if out in DRAWN:
        raise SystemExit(f"two figures are named {out}: two rows of RUNS for one experiment give a dataset the same "
                         f"name")
    DRAWN.add(out)


CROP_MARGIN = 1   # points left blank on each side of a cropped figure


def crop(out, keep_width=None):
    """Crop out to what it draws, CROP_MARGIN to spare (pdfcrop); -> its
    width after, in inches, from the box pdfcrop reports cropping to. Given
    keep_width, the canvas's width in inches, crop its height alone (a
    shared key, as wide as its row of figures): the same box, again, from
    the canvas's left edge to its right."""
    tmp = out.removesuffix(".pdf") + ".crop.pdf"
    done = subprocess.run(["pdfcrop", "--hires", "--verbose", "--margins", str(CROP_MARGIN), out, tmp],
                          capture_output=True, text=True)
    box = re.search(r"^\* Page 1: (\S+) (\S+) (\S+) (\S+)$", done.stdout + done.stderr, re.M)
    if done.returncode == 0 and box and keep_width:
        bottom, top = float(box[2]) - CROP_MARGIN, float(box[4]) + CROP_MARGIN
        done = subprocess.run(["pdfcrop", "--hires", "--bbox", f"0 {bottom} {keep_width * 72} {top}", out, tmp],
                              capture_output=True, text=True)
    if done.returncode != 0 or not box:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SystemExit(f"pdfcrop, cropping {out}:\n{done.stdout}{done.stderr}")
    os.replace(tmp, out)
    return keep_width or (float(box[3]) - float(box[1]) + 2 * CROP_MARGIN) / 72


def figure_widths(cropped):
    """-> every figure's width once cropped, in inches, by name: this
    process's (cropped, crop_drawn's) over those kept in plots/dat/widths.json
    from earlier draws, which it then holds too, so that a draw of some
    figures alone still knows the others' (shared_key)."""
    path = "plots/dat/widths.json"
    widths = json.load(open(path)) if os.path.exists(path) else {}
    widths.update({os.path.basename(p).removesuffix(".pdf"): w for p, w in cropped.items()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(widths, f, indent=0, sort_keys=True)
    return widths


def crop_drawn():
    """Crop every figure this process drew, side by side (pdfcrop takes
    most of a second a figure); -> {figure: its width after, in inches}.
    The shared keys are drawn after, from those widths, and only their
    height cropped."""
    todo = sorted(DRAWN)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        widths = dict(zip(todo, pool.map(crop, todo)))
    print(f"cropped {len(todo)} figure{'s' * (len(todo) != 1)}")
    return widths


def gnuplot(script, **values):
    claim(values["out"])
    run_gnuplot(script, values)


def bar_style(kind):
    """-> a bar kind's sizes: STYLE["bar"]'s, with the kind's own over them."""
    return dict(STYLE["bar"], **STYLE.get(kind, {}))


BAR_KEYS = set()   # every bar figure drawn whose key is above the plot unless KEY_OVERRIDES places it, by name


def key_override(fixed):
    """-> a KEY_OVERRIDES entry's place, rows, offset (dx, dy) in characters,
    (0, 0) if it gives none, the key's font size in points, None if it gives
    none, and the flags it gives, "box" (a border) and "reverse" (each
    entry's sample before its title); all in any order after the rows
    (check_tables has checked its shape)."""
    place, rows, *extras = fixed
    return place, rows, next((e for e in extras if isinstance(e, tuple)), (0, 0)), \
        next((e for e in extras if isinstance(e, (int, float))), None), {e for e in extras if isinstance(e, str)}


def bar_key(out, titles, colors, textures, style):
    """Return `style` augmented with plots/barkey.gp key options for a bar
    figure: nokey for SHARED_KEYS (recording its key for shared_key), or
    KEY_OVERRIDES placement/font/box. Bar keys already put samples first,
    so "reverse" is noted and ignored."""
    name = os.path.basename(out).removesuffix(".pdf")
    BAR_KEYS.add(name)
    if name in MEMBER_KEY:
        SHARED_DRAWN[MEMBER_KEY[name]].append((re.findall(r'"[^"]*"|\S+', titles), dict(
            bars=1, titles=titles, colors=colors, textures=textures, font=style["font"], xticfont=style["xticfont"],
            keyfont=style["keyfont"], keyspacing=1)))
        return dict(style, nokey=1)
    if name not in KEY_OVERRIDES:
        return style
    place, rows, (dx, dy), fontsize, flags = key_override(KEY_OVERRIDES[name])
    if "reverse" in flags:
        note(f"KEY_OVERRIDES {name}: a bar figure's key has its samples first already; \"reverse\" changes nothing")
    print(f"key {out}: {place}, {rows} rows{f', offset {dx:g},{dy:g}' if dx or dy else ''} (KEY_OVERRIDES)"
          f"{f', font {fontsize:g}' if fontsize else ''}{', box' if 'box' in flags else ''}")
    return dict(style, keypos=place, keyrows=rows, **(dict(keyoffset=f"{dx:g},{dy:g}") if dx or dy else {}),
                **(dict(keyfont=fontsize) if fontsize else {}), **(dict(keybox=1) if "box" in flags else {}))


def x_options(x, ks=()):
    """-> lines.gp's options for the axis x; ks, the k values a run tests."""
    options = dict(xlab=XLAB[x])
    if x == "k":
        # A tic at each k tested, and none other, the axis from the first
        # to the last: gnuplot's own tics are round steps of the range,
        # which miss k = 1 and the doubling steps of large_k.
        options.update(xtics=",".join(str(k) for k in sorted(ks)))
    else:
        # A decade axis, its tics as powers of ten: written out, |F| = 100000
        # at the axis's right end reaches past the canvas.
        options.update(logx=1, xfmt="10^{%L}")
    return options


def tic_value(x_name, x):
    """-> a value of the axis x_name as a bar figure's group label writes
    it: |F| or |U| as a power of ten in gnuplot's enhanced text (10^{5}), as
    every one of the experiments is; k as it is."""
    if x_name in ("n_facilities", "n_users"):
        e = round(math.log10(x))
        return f"10^{{{e}}}" if 10 ** e == x else str(x)
    return f"{x:.1g}" if isinstance(x, float) else str(x)


def titles_of(keys):
    """-> what a figure calls each method, pruner, user structure or cone
    configuration: its TITLES entry, or its name; double-quoted, so that a
    title with spaces is one word to the scripts' word()."""
    return ['"%s"' % TITLES.get(k, k) for k in keys]


def lines(dat, out, names, group, keys=None, **options):
    """Draw a line figure via plots/lines.gp (`keys` defaults to `names`;
    filter figures map method columns to pruner keys). Handles SHARED_KEYS,
    TEST_GROUPS, place_key/draw_beside, and post-draw probe verification."""
    keys = list(keys or names)
    titles = titles_of(keys)
    style = dict(STYLE["line"], **(STYLE["test"] if group in TEST_GROUPS else {}))
    options = {"ylab": f"query time ({UNIT})", "scale": PER_SECOND, **options}    # a query time, unless given
    colors, points, _ = looks(keys)
    options = dict(dat=dat, out=out, names=" ".join(names), titles=" ".join(titles), colors=colors, points=points,
                   **style, **options)
    write_line_table(dat, out, list(names), keys, options)
    LINE_FIGURES.add(os.path.basename(out).removesuffix(".pdf"))
    shared = MEMBER_KEY.get(os.path.basename(out).removesuffix(".pdf"))
    if shared:
        # Drawn without its key, which SHARED_KEYS draws once for its figures:
        # what that key shows, exactly as this figure's own would.
        SHARED_DRAWN[shared].append((titles, dict(
            {k: v for k, v in options.items() if k in style}, names=options["names"], titles=options["titles"],
            colors=options["colors"], points=options["points"], ref="1" if options.get("ref") else "",
            mainlab=options.get("mainlab", "") if options.get("ref") else "",
            reflab=options.get("reflab", "reference") if options.get("ref") else "", one=options.get("one", ""))))
        gnuplot("lines", nokey=1, **options)
        return
    if group in TEST_GROUPS:
        gnuplot("lines", **options)
        return
    planned = place_key(options, names, titles, KEY_OVERRIDES.get(os.path.basename(out).removesuffix(".pdf")))
    options.update(planned["options"])
    if "beside" in planned:
        draw_beside(options, planned)
        return
    with tempfile.TemporaryDirectory() as tmp:
        options["probe"] = os.path.join(tmp, "probe")
        gnuplot("lines", **options)
        got = read_probe(options["probe"])
    if any(abs(a - b) > 1e-6 * max(1.0, abs(b)) for a, b in zip(got, planned["geometry"])):
        note(f"{out}: drawn with axes or a plot area other than place_key planned "
              f"({' '.join(f'{v:.4g}' for v in got)} against "
              f"{' '.join(f'{v:.4g}' for v in planned['geometry'])}); look at its key")


def draw_beside(options, planned):
    """A key with no room inside goes outside, beside the plot, on a canvas
    widened by the key, so that the plot keeps the width it has with the key
    inside, every other line figure's: drawn at the key's estimated width,
    and again with the difference while the plot comes out more than half a
    terminal unit narrower or wider than that (twice at most)."""
    out = options["out"]
    claim(out)
    width, height = (float(v.removesuffix("in")) for v in options["size"].split(","))
    target = planned["geometry"][5] - planned["geometry"][4]
    extra = planned["beside"]
    for _ in range(3):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "probe")
            run_gnuplot("lines", dict(options, size=f"{width + extra:.4f}in,{height:g}in", probe=path))
            gap = target - (read_probe(path)[5] - read_probe(path)[4])
        if abs(gap) < 0.5:
            break
        extra += gap / planned["per_inch"]
    else:
        note(f"{out}: its plot is {gap:.1f} units off the other figures' width; look at it")
    print(f"key {out}: the canvas {extra:.2f} in wider for it")


def key_entries(titles, options):
    """-> the text of every entry of lines.gp's key: a line's title each, then
    the reference's two (the solid lines' and the dashed ones') or the line
    at 1's."""
    entries = [t.strip('"') for t in titles]
    if options.get("ref"):
        entries += [options.get("reflab", "reference")] + ([options["mainlab"]] if options.get("mainlab") else [])
    if options.get("one"):
        entries.append(options["one"])
    return entries


SHARED_MEMBERS = {key: [m for row in rows for m in row] for key, rows in SHARED_KEYS.items()}   # its figures
MEMBER_KEY = {m: key for key, members in SHARED_MEMBERS.items() for m in members}   # figure -> its shared key
SHARED_DRAWN = collections.defaultdict(list)   # shared key -> (titles, key options) of each figure drawn
LINE_FIGURES = set()                           # every line figure drawn, by name


def shared_key(name, drawn, widths):
    """Draw plots/key-NAME.pdf via lines.gp keyonly (experiments.SHARED_KEYS,
    STYLE["shared"]). Width matches the widest row of cropped member widths
    (unmeasured members take the mean); height is then cropped to fit."""
    titles, options = drawn[0]
    if any(o != options for _, o in drawn[1:]):
        raise SystemExit(f"SHARED_KEYS {name}: its figures' keys differ (their lines, titles or reference); "
                         f"one key cannot stand for them all")
    options = dict(options, keyfont=STYLE["shared"]["keyfont"])
    out = f"plots/key-{name}.pdf"
    known = {m: widths[m] for m in SHARED_MEMBERS[name] if m in widths}
    width = max(sum(known.get(m, statistics.fmean(known.values())) for m in row) for row in SHARED_KEYS[name])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe")
        run_gnuplot("lines", dict(options, out=os.devnull, keyonly=1, size=f"{width:.4f}in,1in", probe=path))
        probe = read_probe(path)
    _, _, _, _, left, right, bottom, top, hchar, vchar, font, keyfont, keyspacing, _ = probe
    key_w, key_h = hchar * keyfont / font, vchar * keyfont / font * keyspacing
    entries = key_entries(titles, options)
    # As many columns as fit, each as wide as the longest entry (as gnuplot
    # lays a horizontal key out), with a character to spare; the canvas is
    # the rows and a little over. The probe's canvas is an inch tall and has
    # no margins, so its height is the terminal units in an inch.
    column = (max(len(e) for e in entries) + KEY_SAMPLE + 3) * key_w
    cols = max(1, min(len(entries), int((right - left - 2 * key_w) // column)))
    rows = -(-len(entries) // cols)
    height = (rows + 0.8) * key_h / (top - bottom)
    gnuplot("lines", **dict(options, out=out, keyonly=1, keycols=cols, size=f"{width:.4f}in,{height:.3f}in"))
    crop(out, keep_width=width)
    print(f"key {out}: {len(entries)} entries, {rows} row{'s' * (rows > 1)} of {cols}, {width:.3f} in wide, its "
          f"height cropped, for {' / '.join(', '.join(row) for row in SHARED_KEYS[name])}")


# Where lines.gp's key may go inside the plot, in order of preference.
KEY_PLACES = ("top left", "top right", "bottom right", "bottom left", "top center", "bottom center")
KEY_SAMPLE = 3     # lines.gp's samplen, in character widths
SAMPLES = 64       # points tested along each segment of a line


def read_probe(path):
    """-> lines.gp's probe: x0 x1 y0 y1 (the axis ranges), left right bottom
    top (the plot area) and the character's width and height, those six in
    gnuplot's terminal units, then the font size the character is of, the
    key's font size and the key's line spacing, and the canvas's width in
    those units."""
    with open(path) as f:
        return [float(v) for v in f.read().split()]


def read_columns(path, names):
    """-> {name: [(x, y), ...]} of a .dat's first column against each named
    column, NaN where a value is missing."""
    with open(path) as f:
        header = f.readline().split()
        rows = [[float(v) for v in line.split()] for line in f if line.strip()]
    return {n: [(r[0], r[header.index(n)]) for r in rows] for n in names}


def place_key(options, names, titles, fixed=None):
    """-> dict(options=..., geometry=...): place lines.gp's key without
    covering any line.

    Runs a nokey probe draw (read_probe) to get axis ranges, plot area and
    character size, then sizes the key box (1 or 2 columns, padded by
    hchar/2 and vchar/2 for markers, line width and visual margin). Tests
    KEY_PLACES against sampled line segments: takes the first completely
    free box, else the first 2-column box whose occupied slots are free
    (short last column leaves empty slots to lines, drawn with keyclear=1),
    else places the key beside the plot on the right (never widening axes,
    which squashes data). A KEY_OVERRIDES `fixed` tuple (place, rows,
    optional (dx, dy) in hchar/vchar, font pt, "box", "reverse") is used
    verbatim."""
    if fixed:
        # The entry's font before the probe, which reports the key's font
        # that its box is sized by.
        place, rows, (dx, dy), fontsize, flags = key_override(fixed)
        if fontsize:
            options = dict(options, keyfont=fontsize)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe")
        run_gnuplot("lines", dict(options, out=os.devnull, nokey=1, probe=path))
        probe = read_probe(path)
    x0, x1, y0, y1, left, right, bottom, top, hchar, vchar, font, keyfont, keyspacing, canvas = probe
    # The key's characters: its font against the one the probe measured,
    # and each of its lines the spacing apart.
    key_w, key_h = hchar * keyfont / font, vchar * keyfont / font * keyspacing
    logx, logy, scale = options.get("logx", 0), options.get("logy", 1), options["scale"]

    def coord(v, log):  # -> the axis coordinate, log10 on a log axis
        return math.log10(v) if log else v

    tx0, tx1 = coord(x0, logx), coord(x1, logx)
    ty0, ty1 = coord(y0, logy), coord(y1, logy)

    def to_term(x, ty):
        return (left + (right - left) * (coord(x, logx) - tx0) / (tx1 - tx0),
                bottom + (top - bottom) * (ty - ty0) / (ty1 - ty0))

    # Every drawn line as polylines of (x, axis y), split where a value is
    # missing, as gnuplot draws them; the markers are the solid lines' points.
    polylines, markers = [], []
    for path, marked in ((options["dat"], True), (options.get("ref", ""), False)):
        if not path:
            continue
        for points in read_columns(path, names).values():
            run = []
            for x, y in points:
                y *= scale
                if math.isnan(y) or (logy and y <= 0) or (logx and x <= 0):
                    if len(run) > 1:
                        polylines.append(run)
                    run = []
                    continue
                run.append((x, coord(y, logy)))
                if marked:
                    markers.append(run[-1])
            if len(run) > 1:
                polylines.append(run)
    if options.get("one"):
        polylines.append([(x0, coord(1.0, logy)), (x1, coord(1.0, logy))])

    def samples():
        """-> every tested point of the lines, in terminal units."""
        pts = [to_term(x, ty) for x, ty in markers]
        for run in polylines:
            for (xa, ta), (xb, tb) in zip(run, run[1:]):
                (ua, va), (ub, vb) = to_term(xa, ta), to_term(xb, tb)
                pts += [(ua + (ub - ua) * i / SAMPLES, va + (vb - va) * i / SAMPLES) for i in range(SAMPLES + 1)]
        return pts

    entries = key_entries(titles, options)
    longest = max(len(e) for e in entries)
    padx, pady = hchar / 2, vchar / 2

    def box(place, cols, rows=None):
        """-> (rows, (x_lo, x_hi, y_lo, y_hi), slots): the key at place,
        padded, and the slots that hold an entry, each padded alike."""
        rows = rows or -(-len(entries) // cols)
        # As measured on drawn keys (a figure with its key against the same
        # without): the key's ink is within 0.1 of a character of its rows'
        # height, and of this width, which takes a character per column.
        colw = (longest + KEY_SAMPLE + 3) * key_w
        w = cols * colw
        h = rows * key_h
        vert, horiz = place.split()
        xa = {"left": left + hchar, "right": right - hchar - w, "center": (left + right - w) / 2}[horiz]
        ya = top - 0.5 * vchar - h if vert == "top" else bottom + 0.5 * vchar
        # gnuplot fills a vertical key column by column from the top, so the
        # slots left empty are the last column's lowest.
        slots = [(xa + c * colw - padx, xa + (c + 1) * colw + padx,
                  ya + h - (r + 1) * key_h - pady, ya + h - r * key_h + pady)
                 for c, r in (divmod(i, rows) for i in range(len(entries)))]
        return rows, (xa - padx, xa + w + padx, ya - pady, ya + h + pady), slots

    def covered(b, pts):
        return sum(b[0] <= u <= b[1] and b[2] <= v <= b[3] for u, v in pts)

    geometry = probe[:8]
    pts = samples()
    if fixed:
        # KEY_OVERRIDES: the place and rows given, judged by eye, without the
        # white background if a line runs through the key's box, moved by the
        # offset. (Whether one runs through an entry is the check the override
        # is there to pass.)
        _, b, _ = box(place, -(-len(entries) // rows), rows)
        b = (b[0] + dx * hchar, b[1] + dx * hchar, b[2] + dy * vchar, b[3] + dy * vchar)
        clear = dict(keyclear=1) if covered(b, pts) else {}
        offset = dict(keyoffset=f"{dx:g},{dy:g}") if dx or dy else {}
        print(f"key {options['out']}: {place}, {rows} rows{f', offset {dx:g},{dy:g}' if offset else ''} "
              f"(KEY_OVERRIDES){f', font {fontsize:g}' if fontsize else ''}{', no background' if clear else ''}"
              f"{''.join(', ' + f for f in sorted(flags))}")
        return dict(options=dict(keypos=place, keyrows=rows, keyfont=options["keyfont"], **clear, **offset,
                                 **{f"key{f}": 1 for f in flags}), geometry=geometry)
    candidates = [(cols, place) + box(place, cols) for cols in (1, 2) for place in KEY_PLACES]
    candidates = [c for c in candidates if c[3][1] - c[3][0] <= right - left and c[3][3] - c[3][2] <= top - bottom]
    for cols, place, rows, b, _ in candidates:
        if not covered(b, pts):
            print(f"key {options['out']}: {place}, {cols} column{'s' * (cols > 1)}")
            return dict(options=dict(keypos=place, keyrows=rows), geometry=geometry)
    # Else a key whose last column is short may leave its empty slots to the
    # lines, drawn without its white background so that they show there.
    for cols, place, rows, b, slots in candidates:
        if len(slots) < cols * rows and not any(covered(s, pts) for s in slots):
            print(f"key {options['out']}: {place}, {cols} columns, lines through its empty slots")
            return dict(options=dict(keypos=place, keyrows=rows, keyclear=1), geometry=geometry)

    print(f"key {options['out']}: beside the plot (no room inside)")
    # Beside the plot: the key's width, outside it, and how many terminal
    # units make an inch, for draw_beside() to widen the canvas by.
    width = (max(len(e) for e in entries) + KEY_SAMPLE + 4) * key_w
    per_inch = canvas / float(options["size"].split(",")[0].removesuffix("in"))
    return dict(options=dict(keypos=""), geometry=geometry, beside=width / per_inch, per_inch=per_inch)


def time_figures(name, run, groups):
    table = means(f"results/{name}.csv", run, ["total_s"], "time")
    for curve, by_x in sorted(table.items()):
        write_dat(f"plots/dat/{name}/{curve}.dat", [run["x"]] + list(METHODS),
                  [[v] + [by_x[v].get((m, "total_s")) for m in METHODS] for v in sorted(by_x)])
    for g in groups:
        for curve in sorted(table):
            lines(f"plots/dat/{name}/{curve}.dat", f"plots/{g}-{run['experiment']}-time-{curve}.pdf", GROUPS[g],
                  g, **x_options(run["x"], run["ks"]))


PHASE_LINES = {"verify": ("verify_s", f"verification time ({UNIT})"),
               "filter": ("filter_s", f"filtering time ({UNIT})")}


def phase_line_figures(name, run, groups, kind):
    """verify or filter: that phase's mean time per query against the run's
    x, a line per method (per pruner, drawn from FILTER_METHOD, for filter),
    the bulk-loaded trees solid and the pointer tree's curve dashed. Also
    writes *_speedup.dat and draws the matching _speedup figures."""
    column, ylab = PHASE_LINES[kind]
    method = FILTER_METHOD.get if kind == "filter" else (lambda n: n)
    table = means(f"results/{name}_phases.csv", run, [column], "phases")
    for curve, by_x in sorted(table.items()):
        write_dat(f"plots/dat/{name}_{kind}/{curve}.dat", [run["x"]] + list(METHODS),
                  [[v] + [by_x[v].get((m, column)) for m in METHODS] for v in sorted(by_x)])
    for curve in sorted(c for c in table if not c.endswith("_ptr")):
        pointer = [c for c in table if c.startswith(curve + "_") and c.endswith("_ptr")]
        if len(pointer) != 1:
            note(f"{name}: {curve} has {len(pointer)} curves with a pointer tree, not one; not drawn")
            continue
        # The bulk-loaded tree's speedup over the pointer tree: the pointer
        # tree's time over the bulk-loaded one's, so the pointer tree is the
        # line at 1 and above it the bulk-loaded tree is faster.
        bulk, slow = table[curve], table[pointer[0]]
        xs = sorted(set(bulk) & set(slow))
        speedup = f"plots/dat/{name}_{kind}/{curve}_speedup.dat"
        write_dat(speedup, [run["x"]] + list(METHODS),
                  [[x] + [slow[x][(m, column)] / bulk[x][(m, column)]
                          if (m, column) in slow[x] and bulk[x].get((m, column)) else None for m in METHODS]
                   for x in xs])
        for g in groups:
            lines(f"plots/dat/{name}_{kind}/{curve}.dat", f"plots/{g}-{run['experiment']}-{kind}-{curve}.pdf",
                  [method(n) for n in GROUPS[g]], g, keys=GROUPS[g], ylab=ylab,
                  ref=f"plots/dat/{name}_{kind}/{pointer[0]}.dat", mainlab="bulk-loaded",
                  reflab="pointer R*-tree", **x_options(run["x"], run["ks"]))
            lines(speedup, f"plots/{g}-{run['experiment']}-{kind}_speedup-{curve}.pdf",
                  [method(n) for n in GROUPS[g]], g, keys=GROUPS[g],
                  ylab="speedup", scale=1, logy=0,
                  one="pointer R*-tree", **x_options(run["x"], run["ks"]))


def index_rows(path, name, run):
    """-> {(structure, facilities, users): row} for the run's datasets from
    rknn-index-stats CSV (newest row each; matching run.py's run_index
    trees). Extra rows or missing structures are noted."""
    facs = {stem(trees(s, CONE_METHOD)[0]): s for s in run["datasets"]}
    users = {stem(user_index_tree(s)): s for s in run["datasets"]}
    rows, found = {}, set()    # found: (dataset, structure)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            spec = ((facs.get(r["facilities"]) if not r["users"] else None)
                    or (users.get(r["users"]) if not r["facilities"] else None))
            if spec is None:
                note(f"{path}: rows on {r['facilities'] or 'no facility file'} and "
                     f"{r['users'] or 'no user file'}, no dataset of this run; not read")
                continue
            found.add((spec, r["structure"]))
            rows[(r["structure"], r["facilities"], r["users"])] = r
    for spec in run["datasets"]:
        for structure in index_structures(run):
            if (spec, structure) not in found:
                note(f"{path}: {structure} on {label(spec)} is not measured; run.py {name} index measures it")
    return rows


def index_figures(name, run, groups):
    """The user side's construction against |U|, from rknn-index-stats
    -u: its time and its size, a line per structure."""
    table = collections.defaultdict(lambda: collections.defaultdict(dict))  # source -> x -> {structure: row}
    for (structure, _, users), r in index_rows(f"results/{name}_index.csv", name, run).items():
        src = users.split("_usr_")[0]
        table[src][int(r["n_users"])][structure] = r
    for src, by_x in sorted(table.items()):
        xs = sorted(by_x)
        for metric, column, ylab, scale in (("build_time", "seconds", f"construction time ({UNIT})", PER_SECOND),
                                            ("size", "bytes", "size (MB)", 1e-6)):
            dat = f"plots/dat/{name}/{src}_{metric}.dat"
            names = list(dict.fromkeys(n for g in groups for n in GROUPS[g]))
            write_dat(dat, [run["x"]] + names,
                      [[x] + [number(by_x[x][s][column]) if s in by_x[x] else None for s in names] for x in xs])
            for g in groups:
                lines(dat, f"plots/{g}-{run['experiment']}-{metric}-{src}.pdf", list(GROUPS[g]), g, ylab=ylab,
                      scale=scale, **x_options(run["x"], run["ks"]))


CONE_FIGURES = (  # kind in the figure's name, the .dat column, the y axis, its scale
    ("memory", "bytes", "GPU memory (MB)", 1e-6),
    ("build_time", "seconds", f"construction time ({UNIT})", PER_SECOND),
    ("time", "total_s", f"query time ({UNIT})", PER_SECOND),
)


def cone_figures(cone_runs, groups):
    """Combine all CONE runs into memory, build_time, time and speedup line
    figures against |F|; peak_bytes is also written to plots/dat/cone/."""
    table = collections.defaultdict(lambda: collections.defaultdict(dict))  # curve -> x -> {(config, column): value}
    for name, run in cone_runs.items():
        config = name.removeprefix("cone_")
        if os.path.exists(f"results/{name}_index.csv"):
            for (structure, _, _), r in index_rows(f"results/{name}_index.csv", name, run).items():
                if structure == CONE_STRUCTURE:
                    curve, x = axis(run, dict(r, k=run["ks"][0]))
                    for column in ("seconds", "bytes", "peak_bytes"):
                        table[curve][x][(config, column)] = number(r[column])
        else:
            note(f"{name}: no index data yet; run.py {name} index measures it")
        if os.path.exists(f"results/{name}.csv"):
            for curve, by_x in means(f"results/{name}.csv", run, ["total_s"], "time").items():
                for x, at in by_x.items():
                    if (CONE_METHOD, "total_s") in at:
                        table[curve][x][(config, "total_s")] = at[(CONE_METHOD, "total_s")]
        else:
            note(f"{name}: no time data yet; run.py {name} time measures it")
    configs = [cone_name(c) for c in CONE]
    for curve, by_x in sorted(table.items()):
        xs = sorted(by_x)
        for column in ("seconds", "bytes", "peak_bytes", "total_s"):
            write_dat(f"plots/dat/cone/{curve}_{column}.dat", ["n_facilities"] + configs,
                      [[x] + [by_x[x].get((c, column)) for c in configs] for x in xs])
        # Each configuration's speedup over the default: the default's query
        # time over its own, so the default is the line at 1 and above it a
        # configuration is faster.
        default = cone_name(CONE_DEFAULT)
        base = {x: by_x[x].get((default, "total_s")) for x in xs}
        write_dat(f"plots/dat/cone/{curve}_speedup.dat", ["n_facilities"] + configs,
                  [[x] + [base[x] / by_x[x][(c, "total_s")] if base[x] and (c, "total_s") in by_x[x] else None
                          for c in configs] for x in xs])
        for g in groups:
            for kind, column, ylab, scale in CONE_FIGURES + (("speedup", "total_s", "speedup", 1),):
                # A configuration not measured yet would be an empty line,
                # which gnuplot warns about: left out, with a note.
                drawn = [c for c in GROUPS[g] if any((c, column) in by_x[x] for x in xs)]
                for c in set(GROUPS[g]) - set(drawn):
                    note(f"cone_{c} has no {column} data; its {kind} line is left out")
                options = x_options("n_facilities")
                if kind == "speedup":
                    if not all(base.values()):
                        note(f"cone_{default} has no time at every |F|; the speedup figure is not drawn")
                        continue
                    options.update(logy=0)
                if drawn:
                    dat = f"plots/dat/cone/{curve}_{'speedup' if kind == 'speedup' else column}.dat"
                    lines(dat, f"plots/{g}-cone-{kind}-{curve}.pdf", drawn, g, ylab=ylab, scale=scale, **options)


def phase_figures(name, run, groups):
    table = means(f"results/{name}_phases.csv", run, ["filter_s", "verify_s"], "phases")
    totals = means(f"results/{name}.csv", run, ["total_s"], "time") if os.path.exists(f"results/{name}.csv") else {}
    phases = ("filter_s", "verify_s")
    for curve, by_x in sorted(table.items()):
        write_dat(f"plots/dat/{name}_phases/{curve}.dat",
                  [run["x"]] + [f"{m}:{p}" for m in METHODS for p in phases],
                  [[v] + [by_x[v].get((m, p)) for m in METHODS for p in phases] for v in sorted(by_x)])
        # A row of SETTINGS is one setting: its dataset at its k.
        for v in sorted(by_x):
            tag = f"k{v}"
            for g in groups:
                # Methods in ascending total query time, from the timing run,
                # whose totals the paper reports; a method without one goes
                # last.
                total = totals.get(curve, {}).get(v, {})
                order = sorted(GROUPS[g], key=lambda m: total.get((m, "total_s"), math.inf))
                dat = f"plots/dat/{name}_phases/{curve}_{tag}_{g}.dat"
                write_dat(dat, ["method", "filter_s", "verify_s"],
                          [[m, by_x[v].get((m, "filter_s")), by_x[v].get((m, "verify_s"))] for m in order])
                out = f"plots/{g}-{run['experiment']}-phases-{curve}_{tag}.pdf"
                write_table(out, f"phase times ({UNIT})", ["Method", f"Filter ({UNIT})", f"Verify ({UNIT})"],
                            [[TITLES.get(m, m), fmt_val(scaled(by_x[v].get((m, "filter_s")), PER_SECOND)),
                              fmt_val(scaled(by_x[v].get((m, "verify_s")), PER_SECOND))] for m in order],
                            align=["l", "r", "r"])
                gnuplot("phases", dat=dat, out=out,
                        titles=" ".join(titles_of(order)), unit=UNIT, scale=PER_SECOND, **bar_style("phases"))


def total_figures(name, run, groups, kind):
    """Draw SETTINGS `total` (total.gp) or `stacked` (stacked.gp) bars in
    ascending total_s order; `stacked` splits the timing run's total_s by
    the phases run's filter_s / (filter_s + verify_s) share."""
    if not os.path.exists(f"results/{name}.csv"):
        note(f"{name}: no time data yet; run.py {name} time measures it")
        return
    table = means(f"results/{name}.csv", run, ["total_s"], "time")
    phases = means(f"results/{name}_phases.csv", run, ["filter_s", "verify_s"], "phases") if kind == "stacked" else {}
    for curve, by_x in sorted(table.items()):
        for v in sorted(by_x):
            tag = f"k{v}"
            split = phases.get(curve, {}).get(v, {})
            for g in groups:
                order = sorted(GROUPS[g], key=lambda m: by_x[v].get((m, "total_s"), math.inf))
                rows = []
                for m in order:
                    total = by_x[v].get((m, "total_s"))
                    rows.append([m, total])
                    if kind == "stacked":
                        f, ver = split.get((m, "filter_s")), split.get((m, "verify_s"))
                        rows[-1].append(total * f / (f + ver) if None not in (total, f, ver) and f + ver > 0 else None)
                dat = f"plots/dat/{name}_{kind}/{curve}_{tag}_{g}.dat"
                write_dat(dat, ["method", "total_s"] + (["filter_part_s"] if kind == "stacked" else []), rows)
                out = f"plots/{g}-{run['experiment']}-{kind}-{curve}_{tag}.pdf"
                if kind == "stacked":
                    trows = []
                    for m, total, fp in rows:
                        vp = total - fp if None not in (total, fp) else None
                        pct = 100 * fp / total if None not in (total, fp) and total > 0 else None
                        trows.append([TITLES.get(m, m), fmt_val(scaled(total, PER_SECOND)),
                                      fmt_val(scaled(fp, PER_SECOND)), fmt_val(scaled(vp, PER_SECOND)), fmt_val(pct)])
                    write_table(out, f"total query time split by phase ({UNIT})",
                                ["Method", f"Total ({UNIT})", f"Filter part ({UNIT})", f"Verify part ({UNIT})",
                                 "Filter (%)"],
                                trows, align=["l", "r", "r", "r", "r"])
                else:
                    write_table(out, f"total query time ({UNIT})", ["Method", f"Total ({UNIT})"],
                                [[TITLES.get(m, m), fmt_val(scaled(total, PER_SECOND))] for m, total in rows],
                                align=["l", "r"])
                gnuplot(kind, dat=dat, out=out,
                        titles=" ".join(titles_of(order)), unit=UNIT, scale=PER_SECOND, **bar_style(kind))


def phase_bar_figures(name, run, groups, kind):
    """Draw `split` (split.gp) or `paired` (paired.gp) phase bars from one
    .dat. Methods keep one order across groups: ascending timing-run total_s
    at the axis default (methods without one go last)."""
    table = means(f"results/{name}_phases.csv", run, ["filter_s", "verify_s"], "phases")
    totals = means(f"results/{name}.csv", run, ["total_s"], "time") if os.path.exists(f"results/{name}.csv") else {}
    default = {"k": DEFAULT_K, "n_users": DEFAULT_U, "n_facilities": DEFAULT_F}[run["x"]]
    for curve, by_x in sorted(table.items()):
        at = totals.get(curve, {}).get(default, {})
        if not at:
            note(f"{name}: {curve} has no timing run at {XLAB[run['x']]} = {default}; its {kind} figures keep "
                 f"the groups' order")
        for g in groups:
            colors, _, textures = (s.split() for s in looks(GROUPS[g]))
            colour, texture = dict(zip(GROUPS[g], colors)), dict(zip(GROUPS[g], textures))
            order = sorted(GROUPS[g], key=lambda m: at.get((m, "total_s"), math.inf))
            dat = f"plots/dat/{name}_phases/{curve}_{g}.dat"
            write_dat(dat, ["pos", "method", "filter_s", "verify_s", "x"],
                      [[i * (len(order) + 1) + j, m, by_x[x].get((m, "filter_s")), by_x[x].get((m, "verify_s")),
                        tic_value(run["x"], x)] for i, x in enumerate(sorted(by_x)) for j, m in enumerate(order)])
            out = f"plots/{g}-{run['experiment']}-{kind}-{curve}.pdf"
            write_table(out, f"phase times ({UNIT})",
                        [TABLE_XLAB[run["x"]], "Method", f"Filter ({UNIT})", f"Verify ({UNIT})"],
                        [[fmt_x(x), TITLES.get(m, m), fmt_val(scaled(by_x[x].get((m, "filter_s")), PER_SECOND)),
                          fmt_val(scaled(by_x[x].get((m, "verify_s")), PER_SECOND))]
                         for x in sorted(by_x) for m in order],
                        align=["r", "l", "r", "r"])
            key = dict(titles=" ".join(titles_of(order)), colors=" ".join(colour[m] for m in order),
                       textures=" ".join(texture[m] for m in order))
            gnuplot(kind, dat=dat, out=out, names=" ".join(order), xname=BREAKDOWN_X[run["x"]], unit=UNIT,
                    scale=PER_SECOND, **key, **bar_key(out, **key, style=bar_style(kind)))


def control_figures(name, run, groups):
    """Draw POI vs. random-control bar pairs at DEFAULT_K (control.gp);
    skips with a note if any POI set or control lacks a complete run."""
    table = means(f"results/{name}.csv", run, ["total_s"], "time")
    pairs = sorted(poi_pairs(run["u"]), key=lambda pair: pair[1].facilities)
    missing = [kind for kind, poi_set, control in pairs
               if DEFAULT_K not in table.get(label(poi_set), {}) or DEFAULT_K not in table.get(label(control), {})]
    if missing:
        note(f"{name}: {', '.join(missing)} or the control has no complete time data at k = {DEFAULT_K}; "
             f"its control figures are not drawn")
        return
    curve = f"USA_u{users_name(run['u'])}_k{DEFAULT_K}"
    sets = " ".join(f'"{kind.replace("_", " ")}"' for kind, _, _ in pairs)
    nfs = " ".join(f"{poi_set.facilities:,}" for _, poi_set, _ in pairs)
    for g in groups:
        at = [(table[label(p)][DEFAULT_K], table[label(c)][DEFAULT_K]) for _, p, c in pairs]
        dat = f"plots/dat/{name}_control/{curve}_{g}.dat"
        write_dat(dat, ["set", "j", "method", "poi_s", "random_s"],
                  [[s, j, m, p.get((m, "total_s")), c.get((m, "total_s"))]
                   for s, (p, c) in enumerate(at) for j, m in enumerate(GROUPS[g])])
        out = f"plots/{g}-{run['experiment']}-control-{curve}.pdf"
        trows = []
        for (kind, poi_set, _), (p, c) in zip(pairs, at):
            for m in GROUPS[g]:
                pt, ct = p.get((m, "total_s")), c.get((m, "total_s"))
                ratio = pt / ct if pt is not None and ct else None
                trows.append([kind.replace("_", " "), fmt_x(poi_set.facilities), TITLES.get(m, m),
                              fmt_val(scaled(pt, PER_SECOND)), fmt_val(scaled(ct, PER_SECOND)), fmt_val(ratio)])
        write_table(out, f"POI vs random control query time ({UNIT}, k = {DEFAULT_K})",
                    ["POI Set", "Facilities", "Method", f"POI ({UNIT})", f"Random ({UNIT})", "POI / Random"],
                    trows, align=["l", "r", "l", "r", "r", "r"])
        colors, _, textures = looks(GROUPS[g])
        key = dict(titles=" ".join(titles_of(GROUPS[g])), colors=colors, textures=textures)
        gnuplot("control", dat=dat, out=out, names=" ".join(GROUPS[g]), sets=sets, nfs=nfs, unit=UNIT,
                scale=PER_SECOND, **key, **bar_key(out, **key, style=bar_style("control")))


def speedup_figures(name, run, groups):
    """Draw speedup bars over each group's unpruned baseline (speedup.gp),
    coloured and textured by pruner to match breakdown figures."""
    table = means(f"results/{name}.csv", run, ["total_s"], "time")
    colors, _, textures = (s.split() for s in looks(PRUNERS))
    look = dict(zip(PRUNERS, zip(colors, textures)))    # pruner -> (colour, texture)
    for curve, by_x in sorted(table.items()):
        xs = sorted(by_x)
        for g in groups:
            unpruned = next(m for m in GROUPS[g] if pruner_of(m) is None)
            base = {x: by_x[x].get((unpruned, "total_s")) for x in xs}
            if not any(base.values()):
                note(f"{name}: {curve} has no {unpruned} time; its {g} speedup figure is not drawn")
                continue
            shown = [(m, look[pruner_of(m)]) for m in GROUPS[g] if m != unpruned]
            rows = []
            for i, x in enumerate(xs):
                for j, (m, _) in enumerate(shown):
                    t = by_x[x].get((m, "total_s"))
                    rows.append([i * (len(shown) + 1) + j, m, base[x] / t if base[x] and t else None,
                                 tic_value(run["x"], x)])
            dat = f"plots/dat/{name}_speedup/{curve}_{g}.dat"
            write_dat(dat, ["pos", "method", "speedup", "x"], rows)
            out = f"plots/{g}-{run['experiment']}-speedup-{curve}.pdf"
            base_title = TITLES.get(unpruned, unpruned)
            write_table(out, f"speedup over {base_title} (baseline = 1)",
                        [TABLE_XLAB[run["x"]], f"{base_title} ({UNIT})"]
                        + [TITLES.get(pruner_of(m), pruner_of(m)) for m, _ in shown],
                        [[fmt_x(x), fmt_val(scaled(base[x], PER_SECOND))]
                         + [fmt_val(base[x] / by_x[x].get((m, "total_s")) if base[x] and by_x[x].get((m, "total_s"))
                                    else None) for m, _ in shown] for x in xs])
            # The key names the pruners, which the colours stand for (the
            # caption names the pipeline), as the breakdown figures' does.
            key = dict(titles=" ".join(titles_of(pruner_of(m) for m, _ in shown)),
                       colors=" ".join(c for _, (c, _) in shown), textures=" ".join(t for _, (_, t) in shown))
            gnuplot("speedup", dat=dat, out=out, names=" ".join(m for m, _ in shown),
                    xname=BREAKDOWN_X[run["x"]], **key, **bar_key(out, **key, style=bar_style("speedup")))


def breakdown_figures(name, run, groups):
    """Read from the run's own files alone, one per dataset, k and filter
    fanout pair (run.py's breakdown_files), each checked to be that
    dataset's (read_breakdown), each pruner's rows from its filter's; any
    other file in the folder is not read, with a note."""
    shares = collections.defaultdict(list)   # (curve, x, pruner, verdict) -> [share of |U|]
    accepts = collections.Counter()          # (curve, x, pruner) -> accepts over the queries
    folder = f"results/{name}_breakdown"
    files = {file: (spec, k, trees_, pruners) for spec in run["datasets"] for k in run["ks"]
             for file, trees_, pruners in breakdown_files(spec, k)}
    for other in sorted(set(os.listdir(folder)) - set(files)):
        note(f"{folder}/{other} is no dataset, k and fanouts of this run; not read")
    for file, (spec, k, trees_, pruners) in files.items():
        path = f"{folder}/{file}"
        if not os.path.exists(path):
            note(f"{path}: not counted yet; run.py {name} breakdown counts it")
            continue
        for r in read_breakdown(path, trees_, pruners, spec, k, name):
            if r["pruner"] not in PRUNERS:
                continue
            curve, x = axis(run, r)
            for verdict in ("reject", "accept", "undecided"):
                shares[(curve, x, r["pruner"], verdict)].append(int(r[verdict]) / int(r["n_users"]))
            accepts[(curve, x, r["pruner"])] += int(r["accept"])
    points = sorted({(curve, x) for curve, x, _, _ in shares})

    def value(metric, curve, x, pruner):
        if metric == "answer":
            truth = accepts[(curve, x, "infzone")]
            return accepts[(curve, x, pruner)] / truth if truth else None
        got = shares.get((curve, x, pruner, metric))
        return statistics.fmean(got) if got else None

    for curve in sorted({c for c, _ in points}):
        xs = [x for c, x in points if c == curve]
        for metric in ("reject", "accept", "undecided", "answer"):
            write_dat(f"plots/dat/{name}_breakdown/{metric}/{curve}.dat", [run["x"]] + list(PRUNERS),
                      [[x] + [value(metric, curve, x, p) for p in PRUNERS] for x in xs])
        for g in groups:
            # A row per x and pruner, a gap of one bar between the groups of
            # bars; accepted and undecided in multiples of the answer's share
            # of |U|, InfZone's accepts.
            rows = []
            for i, x in enumerate(xs):
                answer = value("accept", curve, x, "infzone")
                for j, p in enumerate(GROUPS[g]):
                    undecided = value("undecided", curve, x, p)
                    rows.append([i * (len(GROUPS[g]) + 1) + j, p, value("answer", curve, x, p),
                                 undecided / answer if answer and undecided is not None else None,
                                 value("reject", curve, x, p), answer,
                                 tic_value(run["x"], x)])
            dat = f"plots/dat/{name}_breakdown/{curve}_{g}.dat"
            write_dat(dat, ["pos", "pruner", "accepted", "undecided", "rejected", "answer", "x"], rows)
            out = f"plots/{g}-{run['experiment']}-breakdown-{curve}.pdf"
            trows = []
            for x in xs:
                answer = value("accept", curve, x, "infzone")
                for p in GROUPS[g]:
                    acc = value("answer", curve, x, p)
                    und_share = value("undecided", curve, x, p)
                    rej = value("reject", curve, x, p)
                    und = und_share / answer if answer and und_share is not None else None
                    rem = None if acc is None or und is None else (0.0 if acc >= 1 else min(1 - acc, und))
                    trows.append([fmt_x(x), TITLES.get(p, p), fmt_val(und), fmt_val(rem),
                                  fmt_val(scaled(acc, 100)), fmt_val(scaled(rej, 100))])
            write_table(out, "pruning breakdown (users per RkNN)",
                        [TABLE_XLAB[run["x"]], "Pruner", "Undecided (per RkNN)", "Unconfirmed Ans (per RkNN)",
                         "Accepted (% Ans)", "Rejected (% Users)"],
                        trows, align=["r", "l", "r", "r", "r", "r"])
            colors, _, textures = looks(GROUPS[g])
            key = dict(titles=" ".join(titles_of(GROUPS[g])), colors=colors, textures=textures)
            gnuplot("breakdown", dat=dat, out=out, names=" ".join(GROUPS[g]), xname=BREAKDOWN_X[run["x"]], **key,
                    **bar_key(out, **key, style=bar_style("breakdown")))


def main():
    configured = check_tables()
    experiments = list(dict.fromkeys(r["experiment"] for r in configured.values()))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", help=f"default: all of {', '.join(experiments)}")
    ap.add_argument("-g", "--group", action="append", default=[], metavar="GROUP",
                    help="draw only this group's figures; repeat for more (default: every group)")
    args = ap.parse_args()
    unknown = set(args.experiments) - set(experiments)
    if unknown:
        raise SystemExit(f"no experiment {', '.join(sorted(unknown))} in RUNS, SETTINGS or CONE")
    groups = set(args.group)
    if groups - set(GROUPS):
        raise SystemExit(f"no group {', '.join(sorted(groups - set(GROUPS)))} in GROUPS")
    chosen = (lambda g: g in groups) if groups else (lambda g: True)
    partial = bool(args.experiments or groups)    # some figures are not drawn again
    if not os.path.isdir("results") or not os.path.isdir("plots"):
        raise SystemExit("run from the directory that holds results/ and plots/")
    if not shutil.which("pdfcrop"):
        raise SystemExit("pdfcrop (TeX Live) is not on PATH; the figures are cropped with it")
    drawing = args.experiments or experiments
    for g in sorted(groups):
        if not any(g in gs for e in drawing for gs in FIGURES.get(e, {}).values()):
            note(f"--group {g}: no figure of {', '.join(drawing)} draws it")
    # Redraw any shared key whose figures are being redrawn (member name starts
    # with GROUP-EXPERIMENT), and remove stale keys absent from SHARED_KEYS.
    for old in glob.glob("plots/key-*.pdf"):
        members = SHARED_MEMBERS.get(os.path.basename(old).removeprefix("key-").removesuffix(".pdf"))
        if members is None or any(m.split("-")[1] in drawing and chosen(m.split("-")[0]) for m in members):
            os.remove(old)
    if not partial:
        # Full redraw regenerates every .dat and table; clear stale outputs
        # from unconfigured runs, datasets or groups.
        shutil.rmtree("plots/dat", ignore_errors=True)
        shutil.rmtree("plots/tables", ignore_errors=True)
    for experiment in drawing:
        # An experiment's rows share its name and contain no '-' inside group,
        # experiment, kind or dataset parts, so these globs match cleanly.
        # Partial --group redraws keep other groups' .dat files intact.
        for pattern in ("plots/{}-{}-*.pdf", "plots/tables/{}-{}-*.md"):
            for old in [p for g in sorted(groups) for p in glob.glob(pattern.format(g, experiment))] if groups \
                    else glob.glob(pattern.format("*", experiment)):
                os.remove(old)
        if not groups:
            for folder in ["cone"] if experiment == "cone" else [n + kind for n, r in configured.items()
                                                                 if r["experiment"] == experiment
                                                                 for kind in DAT_FOLDERS]:
                shutil.rmtree(f"plots/dat/{folder}", ignore_errors=True)
        wanted = {k: tuple(g for g in gs if chosen(g)) for k, gs in FIGURES.get(experiment, {}).items()}
        if experiment == "cone":
            # Its figures set the configurations, each a run, side by side.
            if wanted.get("cone"):
                cone_figures({n: r for n, r in configured.items() if r["experiment"] == "cone"}, wanted["cone"])
            continue
        for name, run in configured.items():
            if run["experiment"] != experiment:
                continue
            for kind, path, draw in (
                    ("time", f"results/{name}.csv", time_figures),
                    ("speedup", f"results/{name}.csv", speedup_figures),
                    ("phases", f"results/{name}_phases.csv", phase_figures),
                    ("total", f"results/{name}.csv", lambda n, r, g: total_figures(n, r, g, "total")),
                    ("stacked", f"results/{name}_phases.csv", lambda n, r, g: total_figures(n, r, g, "stacked")),
                    ("control", f"results/{name}.csv", control_figures),
                    ("split", f"results/{name}_phases.csv", lambda n, r, g: phase_bar_figures(n, r, g, "split")),
                    ("paired", f"results/{name}_phases.csv", lambda n, r, g: phase_bar_figures(n, r, g, "paired")),
                    ("verify", f"results/{name}_phases.csv", lambda n, r, g: phase_line_figures(n, r, g, "verify")),
                    ("filter", f"results/{name}_phases.csv", lambda n, r, g: phase_line_figures(n, r, g, "filter")),
                    ("index", f"results/{name}_index.csv", index_figures),
                    ("breakdown", f"results/{name}_breakdown", breakdown_figures)):
                if not set(MEASURES[kind]) <= set(run["measures"]) or not wanted.get(kind):
                    continue
                if not os.path.exists(path):
                    action = MEASURES[kind][0]
                    note(f"{name}: no {action} data yet; run.py {name} {action} measures it")
                    continue
                draw(name, run, wanted[kind])
    widths = figure_widths(crop_drawn())
    for key, drawn in SHARED_DRAWN.items():
        shared_key(key, drawn, widths)
    if not partial:
        # Every figure was drawn, so a listed one that is not a figure with a
        # key drawn here is misnamed, or has no key to share, or no data yet.
        for key, members in SHARED_MEMBERS.items():
            missing = [m for m in members if m not in LINE_FIGURES | BAR_KEYS]
            if missing:
                note(f"SHARED_KEYS {key}: no figure {', '.join(missing)} with a key was drawn; its key "
                      f"{'leaves it out' if len(missing) < len(members) else 'is not drawn'}")
        for m in KEY_OVERRIDES:
            if m not in LINE_FIGURES | BAR_KEYS:
                note(f"KEY_OVERRIDES: no figure {m} with a key to place was drawn (a line figure, or a split, "
                     f"paired, control, speedup or breakdown figure); it places no key")
    if NOTED:
        print(f"\n{len(NOTED)} note{'s' * (len(NOTED) > 1)}, as printed above:")
        for text in NOTED:
            print(f"  {text}")


if __name__ == "__main__":
    main()
