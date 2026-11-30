# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""The paper's experiments: datasets, k values, measurements and figure styles.

All experiments run on the USA road network (23,947,347 vertices). Defaults
are |F| = 1000, |U| = 10^6, k = 10, 1000 queries and Morton order; each
experiment varies one parameter (or holds |U| = ALL = |V| - |F|, the RT-RkNN
paper's setting). Each run measures the methods its figures draw (FIGURES)
plus cuda-scan (the referee every row's hash is checked against); adding a
method later measures only what is missing.

RUNS defines one row per (experiment, held |F|, held |U|), with its own CSVs
measuring what FIGURES needs (MEASURES): query time, --phases (host-clock
filter_s and verify_s; filter is host work and all GPU work runs in verify),
or rknn-index-stats. Optional flags per row:
  twin       uniform twin over the USA frame with matching |F| and |U|
  breakdown  rknn-prune-stats counts (reject/accept/undecided, no query run)

pointer_users and pointer_facilities compare bulk-loaded R-trees against a
pointer-based R*-tree (rknn-build-rtree --pointer), swapping one tree at a
time (user tree for CPU verification; facility tree for pruner filtering).
user_index times and sizes user-side construction via rknn-index-stats -u
(bulk-loaded tree, pointer R*-tree, and GPU Morton order + upload).

SETTINGS defines single-setting bar figures (phases + timing runs); CONE
sweeps cone tessellations, each configuration but the default (build/) with
its own build (build-cone/, run.py build), measuring rt-cone and
rknn-index-stats over |F|.

FIGURES maps experiments to figure kinds and GROUPS; a speedup figure is
the group's unpruned pipeline method's time (pruner_of) over each other
method's. PALETTE/COLORS and SHAPES/MARKERS/TEXTURES define line and bar
styling.
"""
from dataclasses import replace

from datasets import POI_FACILITIES, POI_USER_POOL, REGION_VERTICES, Spec

METHODS = (
    "rt-cone", "rt-cone-sixr", "rt-cone-12r", "rt-cone-slice", "rt-cone-slice-cudapre", "rt-cone-tplpp",
    "cuda-scan", "cuda-scan-sixr", "cuda-scan-12r", "cuda-scan-slice", "cuda-scan-tplpp",
    "rt-rknn", "rt-infzone", "cuda-infzone", "cuda-slice",
    "cpu-slice", "cpu-infzone", "cpu-tplpp",
)
REFEREE = "cuda-scan"          # every row's hash is checked against its
BINARIES = {"rt": "build/rknn-optix", "cuda": "build/rknn-cuda", "cpu": "build/rknn-cpu"}
PRUNE_STATS = "build/rknn-prune-stats"
INDEX_STATS = "rknn-index-stats"   # in build/, or a cone configuration's build directory
# The pruners the breakdown reports. InfZone's zone is exact, so its accept
# count is the answer size, the denominator of every pruner's answer share.
PRUNERS = ("sixr", "12r", "slice", "tplpp", "infzone")
# A filter figure draws each pruner's filtering from a method whose filter
# phase is that pruner's work on the facility tree alone, on the host: the
# scan pipeline's prepare() for sixr, 12r and slice (cpu-slice's would also
# sort and pack its sigLists); cpu-tplpp's filter for TPL++, the scan's
# prepare() also packing S_fil for the device; and cpu-infzone's zone build
# for InfZone.
FILTER_METHOD = {"sixr": "cuda-scan-sixr", "12r": "cuda-scan-12r", "slice": "cuda-scan-slice",
                 "tplpp": "cpu-tplpp", "infzone": "cpu-infzone"}
# What rknn-index-stats -u measures: the user tree bulk-loaded and as
# the pointer-based R*-tree, and the Morton order and upload in their place.
USER_STRUCTURES = ("user-rtree", "user-rtree-pointer", "user-morton-upload")
# R-tree fanouts by filter, (facility tree, user tree), the same at every
# |F| and |U|. A method runs on its filter's pair (filter_of): the GPU
# methods run their CPU method's filtering code on the facility tree on the
# host, and never walk the user tree, so their user fanout only names the
# file they load. From a sweep of fanouts 8 to 256 on these workloads
# (k = 10 unless said), weighted to the CPU methods' slowest cases, few
# facilities and many users:
#   slice    user 128 verifies fastest from 10^4 to 10^7 users at 100 and
#            1000 facilities (32 costs 8% at 10^6 users, 18% at 100
#            facilities); facility 8 to 32 filter within 2% of each other
#            from 1000 facilities up.
#   tplpp    user 32 is fastest from k = 5 and from 10^4 users up. Its
#            verification walks the facility tree too: against 16, facility
#            32 saves 10% (0.29 ms) at 100 facilities and 10^7 users, for up
#            to 22% (at most 0.02 ms) elsewhere.
#   infzone  facility 8 filters fastest at every |F|; user 32 is fastest or
#            within 1% from 10^4 to 10^6 users, 8% slower than 16 at 10^7.
# sixr and 12r take SLICE's (not swept), rt-rknn InfZone's (it runs
# InfZone's pruning), and cuda-scan and rt-cone, which walk no tree, SLICE's
# files.
FILTER_FANOUTS = {"slice": (16, 128), "sixr": (16, 128), "12r": (16, 128),
                  "tplpp": (32, 32), "infzone": (8, 32)}
# rknn-index-stats -u measures the user tree at one fanout (InfZone, TPL++).
USER_INDEX_FANOUT = 32

# The cone scene's tessellation: (faces, growth), each a build of its own,
# one knob at a time from the default, the build in build/.
CONE_DEFAULT = (16, 1.25)
CONE = [
    # faces  growth
    (16,     1.25),
    (16,     1.1),
    (16,     1.5),
    (16,     2.0),
    (8,      1.25),
    (32,     1.25),
]
CONE_METHOD = "rt-cone"   # the method a cone configuration times
CONE_STRUCTURE = "cone-scene"   # what rknn-index-stats calls the scene it builds


def cone_name(config):
    """(16, 1.25) -> s16_g1.25, a configuration's name in run names, build
    directories, groups and .dat columns."""
    faces, growth = config
    return f"s{faces}_g{growth:g}"

NQ = 1000
ORDER = "morton"
DEFAULT_F, DEFAULT_U, DEFAULT_K = 1000, 1_000_000, 10
K = (1, 5, 10, 15, 20, 25)
K_LARGE = (25, 50, 100, 200)
FACILITIES = (100, 1_000, 10_000, 100_000)
USERS = (1_000, 10_000, 100_000, 1_000_000, 10_000_000)
ALL = "all"    # a held |U| of every vertex the facilities leave, |V| - |F|
POI_KINDS = ("courthouse", "hospital", "post_office", "school")
# USA frame extents: gen_dataset.py draws uniform sets in [0, W) x [0, H).
UNIFORM_W, UNIFORM_H = 5_777_204, 2_412_057


def user_count(source, facilities, users):
    """-> |U|: users, or for ALL every vertex of source the facilities leave."""
    return REGION_VERTICES[source] - facilities if users == ALL else users


def users_name(users):
    """-> a held |U| in a run's name: its count, or all."""
    return ALL if users == ALL else str(users)


def usa(facilities, users=DEFAULT_U, **trees):
    """users: a count, or ALL; trees: pointer_facilities=True or
    pointer_users=True for that tree as the pointer-based R*-tree."""
    return replace(Spec("USA", facilities, user_count("USA", facilities, users)), **trees)


def uniform_twin(spec):
    """The same |F| and |U| as spec, drawn uniformly over the USA frame."""
    return Spec("uniform", spec.facilities, spec.users, width=UNIFORM_W, height=UNIFORM_H)


def poi(kind, users):
    """POI facilities with non-POI USA users (datasets.POI_USER_POOL for ALL)."""
    return Spec(f"USA_{kind}", POI_FACILITIES[kind], POI_USER_POOL[kind] if users == ALL else users)


def poi_pairs(users):
    """-> [(kind, POI dataset, its control)]: each POI set beside a random
    USA set of the same |F| and the same |U| (with ALL, the POI set's: a
    random set leaves a few vertices more)."""
    sets = [(kind, poi(kind, users)) for kind in POI_KINDS]
    return [(kind, spec, usa(spec.facilities, spec.users)) for kind, spec in sets]


# The experiments, each a function of the |F| and |U| it holds -> (x,
# datasets, k values), where x is the CSV column a figure plots it against.
# The parameter an experiment varies, and poi's |F|, are not held, so RUNS
# gives them as None.
EXPERIMENTS = {
    "vary_k":          lambda f, u: ("k", [usa(f, u)], K),
    "vary_users":      lambda f, u: ("n_users", [usa(f, x) for x in USERS], (DEFAULT_K,)),
    "vary_facilities": lambda f, u: ("n_facilities", [usa(n, u) for n in FACILITIES], (DEFAULT_K,)),
    "large_k":         lambda f, u: ("k", [usa(f, u)], K_LARGE),
    # Its control figure draws DEFAULT_K alone.
    "poi":             lambda f, u: ("k", [s for _, p, c in poi_pairs(u) for s in (p, c)], (DEFAULT_K,)),
    # Each point's bulk-loaded and pointer-tree datasets back to back, so
    # they run in the same session.
    "pointer_users":   lambda f, u: ("n_users", [s for x in USERS
                                                 for s in (usa(f, x), usa(f, x, pointer_users=True))], (DEFAULT_K,)),
    "pointer_facilities": lambda f, u: ("n_facilities", [s for n in FACILITIES
                                                         for s in (usa(n, u), usa(n, u, pointer_facilities=True))],
                                        (DEFAULT_K,)),
    "user_index":      lambda f, u: ("n_users", [usa(f, x) for x in USERS], (DEFAULT_K,)),
}
NOT_HELD = {"vary_users": "|U|", "vary_facilities": "|F|", "poi": "|F|",
            "pointer_users": "|U|", "pointer_facilities": "|F|", "user_index": "|U|"}

# What runs: one row per experiment at a held |F| and |U| (a count, or ALL).
# Add a row to run an experiment at another |F| or |U|; set a flag to False
# to leave that measurement out.
RUNS = [
    # experiment        |F|    |U|         twin   breakdown
    ("vary_k",          1000,  DEFAULT_U,  True,  False),
    ("vary_k",          1000,  ALL,        False, False),     # Reproducing RT-RkNN paper
    ("vary_users",      1000,  None,       False, False),     # Our default AND reproducing RT-RkNN paper
    ("vary_users",      100,   None,       False, False),     # Reproducing RT-RkNN paper
    ("vary_facilities", None,  DEFAULT_U,  False, False),
    ("vary_facilities", None,  10000000,   False, True),      # Reproducing RT-RkNN paper
    ("large_k",         1000,  DEFAULT_U,  False, False),
    ("poi",             None,  DEFAULT_U,  False, False),
    ("pointer_users",   1000,  None,       False, False),
    # ("pointer_facilities", None, DEFAULT_U, False, False),    # Not in paper but uncomment if interested (along with its FIGURES entry)
    ("user_index",      1000,  None,       False, False),
]

# The settings the settings experiment measures, bar figures each (per kind
# and group of FIGURES["settings"]): add a row for another setting.
SETTINGS = [
    # |F|   |U|        k
    (1000,  DEFAULT_U, 10),     # the defaults
    # (1000,  ALL,       10),   # every remaining vertex a user, as RT-RkNN's experiments
    # (100,   DEFAULT_U, 10),   # the other |F| of the vary_users rows
]


# Groups, by name: the methods, pruners, user structures or cone
# configurations one figure draws together.
GROUPS = {
    "ALL":        ("rt-cone", "rt-cone-sixr", "rt-cone-12r", "rt-cone-slice", "rt-cone-tplpp", 
                   "cuda-scan", "cuda-scan-sixr", "cuda-scan-12r", "cuda-scan-slice", "cuda-scan-tplpp","rt-rknn", 
                   "rt-infzone", "cuda-infzone", "cuda-slice", "cpu-slice", "cpu-infzone", "cpu-tplpp"),  # Excludes rt-cone-slice-cudapre
    "HEADLINE":   ("rt-cone-slice", "cuda-scan-12r", "rt-rknn", "cuda-slice", "cpu-slice"),
    "PRUNERS":    ("sixr", "12r", "slice", "tplpp"),    # InfZone is a breakdown figure's answer line
    "RT_PRUNERS": ("rt-cone", "rt-cone-sixr", "rt-cone-12r", "rt-cone-slice", "rt-cone-tplpp"),
    "SCAN":       ("cuda-scan", "cuda-scan-sixr", "cuda-scan-12r", "cuda-scan-slice", "cuda-scan-tplpp"),
    "SLICE":      ("cpu-slice", "cuda-slice", "cuda-scan-slice", "rt-cone-slice", "rt-cone-slice-cudapre"),
    "INFZONE":    ("cpu-infzone", "cuda-infzone", "rt-infzone", "rt-rknn"),
    "PUBLISHED":  ("cpu-slice", "cpu-infzone", "cpu-tplpp", "rt-rknn"),
    "CPU":        ("cpu-slice", "cpu-infzone", "cpu-tplpp"),             # the methods that read the user tree
    "FILTERS":    ("sixr", "12r", "slice", "tplpp", "infzone"),          # filter figures: FILTER_METHOD
    "USER_SIDE":  USER_STRUCTURES,
    "CONE":       tuple(cone_name(c) for c in CONE),                     # drop one to leave its line out
}

# What the figures call each method, pruner, user structure or cone
# configuration, as named above: in the line and bar figures' keys and the
# settings bar figures' tic labels. Any text without a quote (spaces are fine;
# gnuplot's enhanced text applies, so ^ and _ raise and lower). A name not
# listed keeps its name.
TITLES = {
    # methods
    "rt-cone":               "rtcone",
    "rt-cone-sixr":          "rtcone-sixr",
    "rt-cone-12r":           "rtcone-12r",
    "rt-cone-slice":         "rtcone-slice",
    "rt-cone-slice-cudapre": "cu-prepass",
    "rt-cone-tplpp":         "rtcone-tpl++",
    "cuda-scan":             "cuscan",
    "cuda-scan-sixr":        "cuscan-sixr",
    "cuda-scan-12r":         "cuscan-12r",
    "cuda-scan-slice":       "cuscan-slice",
    "cuda-scan-tplpp":       "cuscan-tpl++",
    "rt-rknn":               "rt-rknn",
    "rt-infzone":            "rt-infzone",
    "cuda-infzone":          "cu-infzone",
    "cuda-slice":            "cu-slice",
    "cpu-slice":             "cpu-slice",
    "cpu-infzone":           "cpu-infzone",
    "cpu-tplpp":             "cpu-tpl++",
    # pruners (filter, breakdown and speedup figures)
    "sixr":                  "sixr",
    "12r":                   "12r",
    "slice":                 "slice",
    "tplpp":                 "tpl++",
    "infzone":               "infzone",
    # user structures
    "user-rtree":            "bulk load",
    "user-rtree-pointer":    "pointer R*-tree",
    "user-morton-upload":    "z-order + upload",
    # cone configurations
    **{cone_name(c): "n=%d, g=%g%s" % (c[0], c[1], " (def)" if c == CONE_DEFAULT else "") for c in CONE},
}

# Groups for testing, not for the paper: their line figures keep the key
# outside on a wider-aspect, smaller-font canvas where any number of lines
# fits; every other line figure uses the paper's half-column canvas with
# its key inside, where figures.py's place_key finds room for it.
TEST_GROUPS = ("ALL",)

# Figures sharing one key (drawn without keys of their own): either line
# figures or bar figures whose key normally sits above (split, paired,
# control, speedup, breakdown), never mixed. Each entry lists figure stems
# row by row in display order and emits plots/key-NAME.pdf as wide as its
# widest cropped row (height cropped) so scaled font size matches. All
# member figures must have identical keys (lines or bars, titles, colours
# and the reference's entry).
SHARED_KEYS = {
    # name:          rows of figures, each in the order they sit in it
    "headline": (
        ("HEADLINE-vary_k-time-USA_f1000_u1000000",
         "HEADLINE-vary_k-time-uniform_5777204x2412057_f1000_u1000000",
         "HEADLINE-vary_k-time-USA_f1000_u23946347",
         "HEADLINE-large_k-time-USA_f1000_u1000000"),
        ("HEADLINE-vary_facilities-time-USA_u1000000_k10",
         "HEADLINE-vary_facilities-time-USA_u10000000_k10",
         "HEADLINE-vary_users-time-USA_f1000_k10",
         "HEADLINE-vary_users-time-USA_f100_k10"),
    ),
    # Filtering figures over |F| in one page-wide row (breakdown + both
    # pipelines' speedups) at |U| = 10^7, clear of fixed per-query overhead
    # that bounds pruned queries at 10^6.
    "filter": (
        ("PRUNERS-vary_facilities-breakdown-USA_u10000000_k10",
         "RT_PRUNERS-vary_facilities-speedup-USA_u10000000_k10",
         "SCAN-vary_facilities-speedup-USA_u10000000_k10"),
    ),
    # "slice_sweeps": (("SLICE-vary_users-time-USA_f1000_k10", "SLICE-vary_facilities-time-USA_u1000000_k10"),),
    # "infzone_sweeps": (("INFZONE-vary_users-time-USA_f1000_k10", "INFZONE-vary_facilities-time-USA_u1000000_k10"),),
}

# Manual key placement for line figures (where place_key's solid-column box
# rejects a visual fit) and bar figures whose key normally sits above (split,
# paired, control, speedup, breakdown). Value: (place, rows, ...) where
# entries fill column by column, followed in any order by optional (dx, dy)
# offset in axis-font characters (x right, y up), key font size (pt), "box"
# (border), and "reverse" (sample before title; always on for bars). A line
# crossing a line figure's key drops its white background; bar keys always
# keep one.
KEY_OVERRIDES = {
    # figure:                                           place        rows  (offset) (font) ("box") ("reverse")
    "SLICE-vary_users-time-USA_f1000_k10":              ("top left", 3, (-1.5,0), 22, "reverse"),
    "SLICE-vary_facilities-time-USA_u1000000_k10":      ("top left", 5, (-1.5,0), 22, "reverse"),
    "CONE-cone-memory-USA_u1000000_k10":                ("top left", 6, (-1, 0), 20, "reverse"),
    "CONE-cone-speedup-USA_u1000000_k10":               ("bottom left", 6, (-1, 0.25), 20, "reverse"),
    "USER_SIDE-user_index-build_time-USA":              ("bottom right", 3),
    "CPU-pointer_users-verify_speedup-USA_f1000_k10":   ("top left", 4, "reverse"),
    "PUBLISHED-vary_facilities-time-USA_u10000000_k10": ("bottom left", 4, "reverse"),
    # Bar figures with the key placed inside (comment out to move above):
    "HEADLINE-vary_facilities-paired-USA_u1000000_k10": ("top left", 2),
    "HEADLINE-poi-control-USA_u1000000_k10":            ("top left", 2),
}

# Single source of canvas and font sizes (passed by figures.py to gnuplot).
# `size` is scaled to half a column for line figures and a full column for
# bar figures; point sizes cover `font` (axis labels and y tics), `xticfont`,
# `keyfont` (+ `keyspacing`), `linewidth`/`pointsize` (lines), and `valuefont`
# (bar labels). TEST_GROUPS override "line" with "test" (wider-aspect,
# smaller-font canvas for outside keys); BAR_KINDS entries override "bar"
# (e.g. smaller valuefont or half-column canvas). "shared" sets SHARED_KEYS'
# keyfont, scaled to match member figures via the widest cropped row's width.
STYLE = {
    "line": dict(size="5.0in,3.5in", font=22, xticfont=22, keyfont=24, keyspacing=1.1,
                 linewidth=2, pointsize=1.5),
    "test": dict(size="4.4in,2.6in", font=9, xticfont=9, keyfont=9, keyspacing=1),
    "bar":  dict(size="9.5in,3.5in", font=22, xticfont=22, keyfont=22, valuefont=20),
    "paired":  dict(valuefont=14),     # 10 bars at each of 5 values
    "control": dict(valuefont=16),     # 10 bars at each of 4 POI sets
    "speedup": dict(size="5.0in,3.5in", valuefont=16),   # the line canvas: two side by side in a column
    "shared":  dict(keyfont=26),       # the shared keys (SHARED_KEYS)
}
BAR_KINDS = ("speedup", "phases", "total", "stacked", "split", "paired", "control", "breakdown")
STYLE_KEYS = {"line": {"size", "font", "xticfont", "keyfont", "keyspacing", "linewidth", "pointsize"},
              "bar": {"size", "font", "xticfont", "keyfont", "valuefont"}, "shared": {"keyfont"}}

# The unit every time figure uses: its label, and how many make a second
# (the CSVs hold seconds). Query, phase and construction time figures all
# use this unit. Bar figures write times in whole units (plots/value.gp's
# DURATION), which suits microseconds; changing the unit requires revisiting
# that format.
TIME_UNIT = ("µs", 1e6)

# Figures per experiment (applied to every row of it in RUNS, SETTINGS or
# CONE): kind -> tuple of GROUPS (one figure per group and dataset). Unlisted
# kinds or unmeasured rows draw nothing.
#   time, verify:          line plots (verify: bulk solid, pointer dashed)
#   filter, breakdown:     pruner groups (filter: bulk/pointer lines;
#                          breakdown: undecided/unconfirmed users per RkNN)
#   speedup:               bars over group's unpruned baseline (dashed at 1)
#   phases, total, stacked (settings only; ascending timing-run total):
#                          linear filter/verify side-by-side, log total, and
#                          linear total split by phases-run shares
#   split, paired:         phase bars per axis value ordered by default-point
#                          total time (split: mirrored linear around 0;
#                          paired: log filter/verify blocks above cutoff)
#   control (poi only):    at DEFAULT_K, POI (solid) vs. random control
#                          (lighter) bar pairs in ascending |F| on log y
#   index:                 USER_STRUCTURES build time and size (-u)
#   cone (cone only):      CONE configs: memory, build_time, time, speedup
FIGURES = {
    "vary_k":          dict(time=("HEADLINE",)),
    "vary_users":      dict(time=("HEADLINE", "SLICE", "INFZONE", "PUBLISHED")),
    "vary_facilities": dict(time=("HEADLINE", "SLICE", "INFZONE", "PUBLISHED"),
                            speedup=("RT_PRUNERS", "SCAN",),
                            paired=("HEADLINE",),
                            breakdown=("PRUNERS",)),
    "large_k":         dict(time=("HEADLINE",)),
    "poi":             dict(control=("HEADLINE",)),
    "settings":        dict(phases=("ALL",),
                            stacked=("ALL",)),
    "pointer_users":   dict(verify=("CPU",)),
    # "pointer_facilities": dict(filter=("FILTERS",)),      # uncomment with its row of RUNS
    "user_index":      dict(index=("USER_SIDE",)),
    "cone":            dict(cone=("CONE",)),
}

# Colours, line markers and bar textures: listed COLORS/MARKERS win, while
# unlisted entries cycle PALETTE/SHAPES skipping values already taken in that
# figure (figures.py refuses duplicate colour+marker pairs). Bars inherit the
# TEXTURES entry at their marker's SHAPES slot for greyscale distinction.
# Methods style lines and split/paired/control bars; pruners style breakdown,
# speedup and filter figures (phases/total/stacked colour by phase). Colours
# are "#rrggbb" or gnuplot colour names; markers are pdfcairo point types
# (filled: 7 circle, 5 square, 9 triangle, 13 diamond, 11 inverted triangle;
# open: one less); textures are white-over-bar gnuplot fill patterns (0
# none, 5/4 diagonals, 1 crosshatch, 7/6 dense diagonals, 2 fine crosshatch
# kept last as it pales bars like a tint; 3 omitted as solid fill hides the
# bar).
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SHAPES = (7, 5, 9, 13, 11, 6, 4)
TEXTURES = (0, 5, 4, 1, 6, 7, 2)
# Vivid hues separated by >= 18 in OKLab within every paper figure (PALETTE's
# close pairs — orange/red, blue/violet, orange/pink/yellow, aqua/green —
# never meet); markers and textures cover colour-blind readers. Pipeline
# figures colour by pruner (sixr violet, 12r green, slice red, tplpp amber;
# unpruned grey), except cuda-scan-slice in pink beside rt-cone-slice in
# SLICE figures. Elsewhere: RT-RkNN black, CUDA ports blue, RT-InfZone red,
# CPU originals amber/pink, CUDA prepass aqua. Markers stay constant per
# method and differ across pipelines so ALL distinguishes them.
COLORS = {
    # methods: HEADLINE, SLICE, INFZONE, RT_PRUNERS and SCAN
    "rt-cone":               "#808080",   # grey, unpruned
    "rt-cone-sixr":          "#6250d6",   # violet, sixr
    "rt-cone-12r":           "#2ca02c",   # green, 12r
    "rt-cone-slice":         "#e41a1c",   # red, slice
    "rt-cone-tplpp":         "#eda100",   # amber, tplpp
    "rt-cone-slice-cudapre": "#1baf7a",   # aqua
    "cuda-scan":             "#808080",   # grey, unpruned
    "cuda-scan-sixr":        "#6250d6",   # violet, sixr
    "cuda-scan-12r":         "#2ca02c",   # green, 12r
    "cuda-scan-slice":       "#e87ba4",   # pink
    "cuda-scan-tplpp":       "#eda100",   # amber, tplpp
    "rt-rknn":               "#000000",   # black
    "cuda-slice":            "#2a78d6",   # blue
    "cuda-infzone":          "#2a78d6",   # blue
    "rt-infzone":            "#e41a1c",   # red
    "cpu-slice":             "#eda100",   # amber
    "cpu-infzone":           "#e87ba4",   # pink
    # pruners
    "sixr":                  "#6250d6",   # violet
    "12r":                   "#2ca02c",   # green, as cuda-scan-12r
    "slice":                 "#e41a1c",   # red, as rt-cone-slice
    "tplpp":                 "#eda100",   # amber
    "infzone":               "#e87ba4",   # pink, as cpu-infzone (its filter line)
}
MARKERS = {
    # methods: a shape of its own in each figure it is in
    "rt-cone":               5,    # square
    "rt-cone-sixr":          13,   # diamond
    "rt-cone-12r":           9,    # triangle
    "rt-cone-slice":         7,    # circle
    "rt-cone-tplpp":         11,   # inverted triangle
    "rt-cone-slice-cudapre": 5,    # square
    "cuda-scan":             7,    # circle
    "cuda-scan-sixr":        9,    # triangle
    "cuda-scan-12r":         5,    # square
    "cuda-scan-slice":       11,   # inverted triangle
    "cuda-scan-tplpp":       13,   # diamond
    "rt-rknn":               11,   # inverted triangle
    "cuda-slice":            13,   # diamond
    "cuda-infzone":          9,    # triangle
    "rt-infzone":            13,   # diamond
    "cpu-slice":             9,    # triangle
    "cpu-infzone":           5,    # square
    # pruners (filter, breakdown and speedup figures)
    "sixr":                  9,    # triangle
    "12r":                   5,    # square, as cuda-scan-12r
    "slice":                 7,    # circle, as rt-cone-slice
    "tplpp":                 13,   # diamond
    "infzone":               11,   # inverted triangle
}


# What each kind of figure is drawn from: run.py's actions.
MEASURES = {"time": ("time",), "speedup": ("time",), "phases": ("phases", "time"), "total": ("time",),
            "stacked": ("phases", "time"), "split": ("phases", "time"), "paired": ("phases", "time"),
            "control": ("time",),
            "verify": ("phases",), "filter": ("phases",), "breakdown": ("breakdown",), "index": ("index",),
            "cone": ("time", "index")}


def runs():
    """-> {name: dict(experiment, f, u, x, datasets, ks, measures)} for all
    RUNS, SETTINGS and CONE rows. RUNS names append _f<F> / _u<U> (_uall)
    when non-default; SETTINGS rows are settings_f<F>_u<U>_k<k> (time +
    phases); CONE rows are cone_<cfg> over FACILITIES with their build dir."""
    out = {}
    for f, u, k in SETTINGS:
        name = f"settings_f{f}_u{users_name(u)}_k{k}"
        if name in out:
            raise SystemExit(f"SETTINGS has |F| = {f}, |U| = {u}, k = {k} twice")
        out[name] = dict(experiment="settings", f=f, u=u, x="k", datasets=[usa(f, u)], ks=(k,),
                         measures=("time", "phases"))
    for config in CONE:
        name = f"cone_{cone_name(config)}"
        if name in out:
            raise SystemExit(f"CONE has {config} twice")
        out[name] = dict(experiment="cone", f=None, u=DEFAULT_U, x="n_facilities",
                         datasets=[usa(n) for n in FACILITIES], ks=(DEFAULT_K,), measures=MEASURES["cone"],
                         cone=config, build="build" if config == CONE_DEFAULT else f"build-cone/{cone_name(config)}")
    for experiment, f, u, twin, breakdown in RUNS:
        given = {"|F|": f, "|U|": u}
        for held, value in given.items():
            if (value is None) != (NOT_HELD.get(experiment) == held):
                raise SystemExit(f"RUNS: {experiment} {'varies' if value is not None else 'holds'} {held}, "
                                 f"so give it as {'None' if value is not None else 'a value'}")
        name = experiment + (f"_f{f}" if f not in (None, DEFAULT_F) else "") \
                          + (f"_u{users_name(u)}" if u not in (None, DEFAULT_U) else "")
        if name in out:
            raise SystemExit(f"RUNS has {experiment} at |F| = {f}, |U| = {u} twice")
        x, datasets, ks = EXPERIMENTS[experiment](f, u)
        if twin:
            datasets = datasets + [uniform_twin(s) for s in datasets]
        drawn = FIGURES.get(experiment, {})
        measures = tuple(m for m in ("time", "phases", "index") if any(m in MEASURES.get(k, ()) for k in drawn))
        measures += ("breakdown",) if breakdown else ()
        out[name] = dict(experiment=experiment, f=f, u=u, x=x, datasets=datasets, ks=ks, measures=measures)
    return out


# What each kind's groups name.
KINDS = {"time": METHODS, "speedup": METHODS, "phases": METHODS, "total": METHODS, "stacked": METHODS,
         "split": METHODS, "paired": METHODS, "control": METHODS, "verify": METHODS, "breakdown": PRUNERS, "filter": PRUNERS, "index": USER_STRUCTURES, "cone": tuple(cone_name(c) for c in CONE)}


def pruner_of(method):
    """-> the pruner in a method's name (cuda-scan-slice's slice), or None
    (rt-cone, cuda-scan: a pipeline unpruned)."""
    return next((p for p in method.split("-") if p in PRUNERS), None)


def filter_of(method):
    """-> the filter whose fanouts a method takes (FILTER_FANOUTS): its
    pruner, InfZone's for rt-rknn, SLICE's for a method with none."""
    return "infzone" if method == "rt-rknn" else pruner_of(method) or "slice"


def fanouts(method):
    """-> (facility, user): the fanouts of the trees a method runs on."""
    return FILTER_FANOUTS[filter_of(method)]


def trees_at(spec, pair):
    """-> (facility .rtree, user .rtree) of a dataset at a fanout pair."""
    facility, user = pair
    return spec.facilities_rtree_path(fanout=facility), spec.users_rtree_path(fanout=user)


def trees(spec, method):
    """-> (facility .rtree, user .rtree): the files a method runs on for a dataset."""
    return trees_at(spec, fanouts(method))


def user_index_tree(spec):
    """-> the user .rtree rknn-index-stats -u measures for a dataset."""
    return spec.users_rtree_path(fanout=USER_INDEX_FANOUT)


def methods_for(run, kind):
    """-> methods to measure for `kind` ("time" or "phases") in METHODS order:
    all methods from FIGURES groups needing `kind` (mapping filter ->
    FILTER_METHOD and cone -> CONE_METHOD) plus REFEREE (empty if none).
    A kind drawn from both (MEASURES: phases, stacked, split, paired) has its
    methods in both: their order, and a stacked figure's bar, come from the
    timing run."""
    figures = {k: gs for k, gs in FIGURES.get(run["experiment"], {}).items() if kind in MEASURES[k]}
    wanted = set()
    for k, gs in figures.items():
        if k == "cone":
            wanted.add(CONE_METHOD)
        else:
            wanted |= {FILTER_METHOD[n] if k == "filter" else n for g in gs for n in GROUPS[g]}
    return [m for m in METHODS if m in wanted or (wanted and m == REFEREE)]


def index_structures(run):
    """-> the rknn-index-stats structures a run's figures are drawn from: the
    cone scene for a cone configuration, else those of the index groups
    FIGURES lists for its experiment."""
    if "cone" in run:
        return (CONE_STRUCTURE,)
    return tuple(dict.fromkeys(n for g in FIGURES.get(run["experiment"], {}).get("index", ()) for n in GROUPS[g]))


def check_tables():
    """A name that matches nothing would only drop a measurement, a figure or
    a line, silently, so every cross-referenced name across the tables above
    must resolve."""
    if set(FILTER_FANOUTS) != set(PRUNERS):
        raise SystemExit(f"FILTER_FANOUTS has {', '.join(FILTER_FANOUTS)}: give PRUNERS' each a pair, and no other")
    configured = runs()
    for experiment, kinds in FIGURES.items():
        if experiment not in EXPERIMENTS and experiment not in ("settings", "cone"):
            raise SystemExit(f"FIGURES names {experiment}, which is not an experiment")
        for kind, groups in kinds.items():
            if kind not in KINDS:
                raise SystemExit(f"FIGURES {experiment}: {kind} is not one of {', '.join(KINDS)}")
            for own, own_kinds in (("settings", ("phases", "total", "stacked")), ("cone", ("cone",)),
                                   ("poi", ("control",))):
                if (kind in own_kinds) != (experiment == own):
                    raise SystemExit(f"FIGURES {experiment}: {', '.join(own_kinds)} figures belong to the {own} "
                                     f"experiment ({own.upper()}), and it draws nothing else")
            if isinstance(groups, str):
                raise SystemExit(f"FIGURES {experiment}: {kind}=({groups!r}) is a string, not a tuple of "
                                 f"groups; one group needs a trailing comma: ({groups!r},)")
            if not any(r["experiment"] == experiment and set(MEASURES[kind]) <= set(r["measures"])
                       for r in configured.values()):
                print(f"note: FIGURES lists {kind} for {experiment}, which no row of RUNS measures; nothing drawn")
            for g in groups:
                if g not in GROUPS:
                    raise SystemExit(f"FIGURES {experiment}: {kind} group {g} is not in GROUPS")
                if set(GROUPS[g]) - set(KINDS[kind]):
                    raise SystemExit(f"FIGURES {experiment}: {kind} group {g} has "
                                     f"{', '.join(sorted(set(GROUPS[g]) - set(KINDS[kind])))}, "
                                     f"which a {kind} figure cannot draw")
                # A speedup figure is the group's unpruned method's time over
                # each other method's, coloured by their pruners, so one of
                # each.
                pruners = [pruner_of(m) for m in GROUPS[g]]
                if kind == "speedup" and (pruners.count(None) != 1 or len(set(pruners)) != len(pruners)):
                    raise SystemExit(f"FIGURES {experiment}: speedup group {g} needs one method with no pruner in "
                                     f"its name, its baseline, and the others each a pruner of its own")
    for g, names in GROUPS.items():
        if not any(set(names) <= set(drawable) for drawable in KINDS.values()):
            raise SystemExit(f"GROUPS {g} must name only methods, only pruners, only USER_STRUCTURES or only "
                             f"CONE configurations")
    if CONE_METHOD not in METHODS or set(FILTER_METHOD.values()) - set(METHODS):
        raise SystemExit("CONE_METHOD and FILTER_METHOD must name methods")
    if set(FILTER_METHOD) != set(PRUNERS):
        raise SystemExit("FILTER_METHOD must give a method for every pruner")
    if isinstance(TEST_GROUPS, str) or set(TEST_GROUPS) - set(GROUPS):
        raise SystemExit(f"TEST_GROUPS must be a tuple of groups: {TEST_GROUPS!r}")
    # A figure name is GROUP-EXPERIMENT-KIND-DATASET (figures.py); one that
    # names no group or experiment can never be drawn, and a figure under two
    # keys would have no single one.
    seen = {}
    for key, rows in SHARED_KEYS.items():
        if not key.replace("_", "").isalnum():
            raise SystemExit(f"SHARED_KEYS {key!r}: a name of letters, digits and _ only, as it names a file")
        if not isinstance(rows, tuple) or not rows or any(not isinstance(row, tuple) or not row for row in rows):
            raise SystemExit(f"SHARED_KEYS {key}: a tuple of rows, each a tuple of figure names; "
                             f"a tuple of one needs a trailing comma")
        for m in (m for row in rows for m in row):
            parts = m.split("-") if isinstance(m, str) else []
            if not parts or m.endswith(".pdf") or len(parts) < 4 or parts[0] not in GROUPS or \
                    parts[1] not in set(FIGURES) | set(EXPERIMENTS):
                raise SystemExit(f"SHARED_KEYS {key}: {m!r} is not a figure name, GROUP-EXPERIMENT-KIND-DATASET "
                                 f"as plots/ names it, without .pdf")
            if m in seen:
                raise SystemExit(f"SHARED_KEYS: {m} is under both {seen[m]} and {key}")
            seen[m] = key
    for m, fixed in KEY_OVERRIDES.items():
        parts = m.split("-")
        if m.endswith(".pdf") or len(parts) < 4 or parts[0] not in GROUPS or \
                parts[1] not in set(FIGURES) | set(EXPERIMENTS):
            raise SystemExit(f"KEY_OVERRIDES: {m!r} is not a figure name, GROUP-EXPERIMENT-KIND-DATASET as plots/ "
                             f"names it, without .pdf")
        if m in seen or parts[0] in TEST_GROUPS:
            raise SystemExit(f"KEY_OVERRIDES: {m} has no key of its own to place (SHARED_KEYS or TEST_GROUPS)")
        shape = isinstance(fixed, tuple) and 2 <= len(fixed) <= 6 and isinstance(fixed[0], str)
        vert, _, horiz = fixed[0].partition(" ") if shape else ("", "", "")
        extras = list(fixed[2:]) if shape else []
        offsets = [e for e in extras if isinstance(e, tuple)]
        fonts = [e for e in extras if isinstance(e, (int, float)) and not isinstance(e, bool)]
        flags = [e for e in extras if e in ("box", "reverse")]
        if vert not in ("top", "bottom") or horiz not in ("left", "right", "center") or \
                not isinstance(fixed[1], int) or isinstance(fixed[1], bool) or fixed[1] < 1 or \
                len(offsets) > 1 or len(fonts) > 1 or not all(f > 0 for f in fonts) or \
                len(set(flags)) != len(flags) or len(offsets) + len(fonts) + len(flags) != len(extras) or \
                not all(len(o) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in o)
                        for o in offsets):
            raise SystemExit(f"KEY_OVERRIDES {m}: {fixed!r}; give (place, rows), then if wanted, in any order, an "
                             f"offset (dx, dy), a font size, \"box\" and \"reverse\": \"top\" or \"bottom\" and "
                             f"\"left\", \"right\" or \"center\", a number of rows, an offset in characters, the "
                             f"key's font in points, a border and the samples first")
    # A size a script reads but STYLE does not give would stop gnuplot, and a
    # misspelt one would be ignored.
    for kind, want in STYLE_KEYS.items():
        if set(STYLE[kind]) != want:
            raise SystemExit(f"STYLE[{kind!r}] must give exactly {', '.join(sorted(want))}")
    if set(STYLE["test"]) - STYLE_KEYS["line"]:
        raise SystemExit(f"STYLE['test'] may give only line sizes: {', '.join(sorted(STYLE_KEYS['line']))}")
    if set(BAR_KINDS) - set(KINDS):
        raise SystemExit(f"BAR_KINDS: {', '.join(sorted(set(BAR_KINDS) - set(KINDS)))} is no kind of KINDS")
    for kind, sizes in STYLE.items():
        if kind not in ("line", "test", "bar", "shared") and (kind not in BAR_KINDS or set(sizes) - STYLE_KEYS["bar"]):
            raise SystemExit(f"STYLE[{kind!r}]: only a kind of BAR_KINDS has sizes of its own, and only bar sizes: "
                             f"{', '.join(sorted(STYLE_KEYS['bar']))}")
    # The label goes into a quoted gnuplot string.
    if not TIME_UNIT[0] or set(TIME_UNIT[0]) & set("'\"") or not TIME_UNIT[1] > 0:
        raise SystemExit(f"TIME_UNIT {TIME_UNIT!r}: a label without quotes and how many make a second")
    for n, c in COLORS.items():
        if n not in set(METHODS) | set(PRUNERS) or not c or " " in c or "'" in c:
            raise SystemExit(f"COLORS {n}: {c!r}; the name must be a method or a pruner, the colour one word")
    # lines.gp reads a marker as a whole number, a pdfcairo point type, and
    # the bar scripts a texture as a fill pattern, one per marker: a bar's
    # texture stands for its line's marker, so no two may be the same.
    whole = lambda v, lo, hi: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi
    if not SHAPES or len(set(SHAPES)) != len(SHAPES) or not all(whole(p, 1, 15) for p in SHAPES):
        raise SystemExit(f"SHAPES {SHAPES!r}: one or more pdfcairo point types, 1 to 15, none twice")
    if len(TEXTURES) != len(SHAPES) or len(set(TEXTURES)) != len(TEXTURES) or \
            not all(whole(t, 0, 7) and t != 3 for t in TEXTURES):
        raise SystemExit(f"TEXTURES {TEXTURES!r}: a fill pattern per marker of SHAPES, 0 to 7 but 3 (a solid "
                         f"fill), none twice")
    for n, p in MARKERS.items():
        if n not in set(METHODS) | set(PRUNERS) or p not in SHAPES:
            raise SystemExit(f"MARKERS {n}: {p!r}; the name must be a method or a pruner, the marker one of SHAPES, "
                             f"whose place gives its bars' texture")
    # figures.py double-quotes a title inside a single-quoted gnuplot string.
    for n, t in TITLES.items():
        if n not in set(METHODS) | set(PRUNERS) | set(USER_STRUCTURES) | {cone_name(c) for c in CONE} or \
                not t.strip() or '"' in t or "'" in t:
            raise SystemExit(f"TITLES {n}: {t!r}; the name must be a method, pruner, user structure or cone "
                             f"configuration, the title not empty and without quotes")
    return configured


def binary(method, run=None):
    """-> the binary that registers method, by its prefix (rt-, cuda-, cpu-);
    a cone run's rt- methods come from its configuration's build."""
    prefix = method.split("-")[0]
    if run and "build" in run and prefix == "rt":
        return f"{run['build']}/rknn-optix"
    return BINARIES[prefix]


def tree_tag(facilities_pointer, users_pointer):
    """-> what a dataset's name gains for a tree that is the pointer-based
    R*-tree: _fac_ptr, _usr_ptr, or nothing for bulk-loaded trees."""
    return ("_fac_ptr" if facilities_pointer else "") + ("_usr_ptr" if users_pointer else "")


def label(spec):
    """-> a dataset's name in file names and figures, e.g. USA_f1000_u1000000."""
    return (f"{spec.source_name()}_f{spec.facilities}_u{spec.users}"
            + tree_tag(spec.pointer_facilities, spec.pointer_users))
