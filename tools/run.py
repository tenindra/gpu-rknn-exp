#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Run the measurements in experiments.py's RUNS, one process per
(dataset, method).

    run.py RUN|all prepare           generate missing point and .rtree files
    run.py RUN|all build             configure/build build-cone/<cfg>/
    run.py RUN|all time              timing run       -> results/RUN.csv
    run.py RUN|all phases            --phases run     -> results/RUN_phases.csv
    run.py RUN|all index             rknn-index-stats -> results/RUN_index.csv
    run.py RUN|all breakdown [-j N]  rknn-prune-stats -> results/RUN_breakdown/
    run.py RUN|all check             verify every time/phases hash vs. cuda-scan

RUN names a row of RUNS/SETTINGS/CONE (or `all` for every row supporting the
action); --dry-run prints commands only. Run from the repo root holding tools/,
build/, data/ and results/.

Notes:
  * Cone configs (CONE != default) get separate build-cone/<cfg>/ directories
    mirroring build/'s toolchain options with their own RKNN_CONE_SEGMENTS /
    RKNN_CONE_GROWTH, supplying rknn-optix and rknn-index-stats for that row.
  * time/phases measure cuda-scan plus FIGURES' groups (experiments.methods_for;
    named rows with no groups are refused, `all` skips them). Each method uses
    its filter's fanout pair (FILTER_FANOUTS); `prepare` builds all needed
    fanouts, `breakdown` runs one process per fanout pair, and `check` matches
    hashes by point set. `index` runs one fresh process per dataset/structure.
  * Execution runs datasets outer, methods inner, so the methods behind one
    point of a figure run back to back (GPU timings move between sessions).
    Complete outputs in results/ are skipped (with a summary
    warning) to support resuming; move old CSVs aside to re-run cleanly.
  * Time only on an idle GPU with persistence mode on: time/phases/index stop
    if PCIe runs below hardware capability (check_pcie) and warn if
    persistence is off (check_persistence). breakdown may run with -j, never
    beside a timing run.
"""
import argparse
import collections
import concurrent.futures
import csv
import os
import re
import subprocess
import sys

from experiments import (BINARIES, CONE_DEFAULT, CONE_METHOD, FILTER_FANOUTS, INDEX_STATS, NQ, ORDER, PRUNERS,
                         PRUNE_STATS, REFEREE, USER_INDEX_FANOUT, binary, check_tables, fanouts, index_structures,
                         label, methods_for, trees, trees_at, user_index_tree)

GEN_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_dataset.py")
BUILD_RTREE = "build/rknn-build-rtree"
DRY_RUN = False


def sh(cmd):
    print(" ".join(cmd), flush=True)
    if not DRY_RUN:
        subprocess.run(cmd, check=True)


SKIPPED = []   # the measurements a step skipped as already in results/, for the warning at its end


def skip(what):
    print(f"skip {what}", flush=True)
    SKIPPED.append(what)


def stem(path):
    """data/rtree/USA_fac_n1000_s1_fanout8.rtree -> the CSV's facilities/users value."""
    return os.path.basename(path).removesuffix(".rtree")


def point_set(name):
    """Strip _fanoutN(_ptr) so CSV stems match by underlying point set
    regardless of per-filter fanout (FILTER_FANOUTS)."""
    return re.sub(r"_fanout\d+(_ptr)?$", "", name)


def tree_jobs(run):
    """-> {(spec, side, fanout)}, side "fac" or "usr": every tree the run's
    measurements read. A timing or phases run its methods' trees (trees),
    a breakdown each pruner's filter's, an index run the cone method's
    facility tree or, for the user side alone, the user tree at
    USER_INDEX_FANOUT."""
    jobs = set()
    for spec in run["datasets"]:
        pairs = {fanouts(m) for kind in ("time", "phases") if kind in run["measures"] for m in methods_for(run, kind)}
        if "breakdown" in run["measures"]:
            pairs |= {FILTER_FANOUTS[p] for p in PRUNERS}
        if "index" in run["measures"]:
            if "cone" in run:
                jobs.add((spec, "fac", fanouts(CONE_METHOD)[0]))
            else:
                jobs.add((spec, "usr", USER_INDEX_FANOUT))
        jobs |= {(spec, "fac", f) for f, _ in pairs} | {(spec, "usr", u) for _, u in pairs}
    return jobs


def breakdown_files(spec, k):
    """-> [(file name, (facility .rtree, user .rtree), pruners)]: rknn-prune-stats
    counts every pruner on the trees it is given, so one process per filter
    fanout pair (FILTER_FANOUTS), each pruner's rows read from its own filter's."""
    groups = collections.defaultdict(list)
    for p in PRUNERS:
        groups[FILTER_FANOUTS[p]].append(p)
    return [(f"{label(spec)}_k{k}_fanout{f}_{u}.csv", trees_at(spec, (f, u)), tuple(ps))
            for (f, u), ps in groups.items()]


def newest_runs(path):
    """-> {(method, facilities, users): rows of that configuration's newest run}."""
    found = collections.defaultdict(lambda: collections.defaultdict(list))
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                found[(row["method"], row["facilities"], row["users"])][row["run"]].append(row)
    return {key: by_run[max(by_run)] for key, by_run in found.items()}


def complete(rows, ks, phases):
    """True iff `rows` matches this tool's NQ, ORDER, and `--phases` mode
    (non-empty filter_s/verify_s) and contains every (k, q) with exact pass
    multiplicity (first NQ facilities once, or NQ // |F| whole passes when
    |F| < NQ); row count alone would accept truncated or mismatched runs."""
    if not rows:
        return False
    queries = min(NQ, int(rows[0]["n_facilities"]))
    want = collections.Counter({(k, q): NQ // queries for k in ks for q in range(queries)})
    return (all(r["nq"] == str(NQ) and r["order"] == ORDER
                and bool(r["filter_s"]) == phases and bool(r["verify_s"]) == phases for r in rows)
            and collections.Counter((int(r["k"]), int(r["q"])) for r in rows) == want)


def prepare(selected):
    jobs = []
    for spec, side, fanout in {job for run in selected.values() for job in tree_jobs(run)}:
        if side == "fac":
            jobs.append((spec.facilities_rtree_path(fanout=fanout), spec.facilities_path(), spec, fanout,
                         ["--facilities", str(spec.facilities)], spec.facility_build_args()))
        else:
            jobs.append((spec.users_rtree_path(fanout=fanout), spec.users_path(), spec, fanout,
                         ["--users", str(spec.users)], spec.user_build_args()))
    seen, made = set(), set()
    for rtree, points, spec, fanout, count, build_args in sorted(jobs, key=lambda job: job[0]):
        if rtree in seen or os.path.exists(rtree):
            continue
        seen.add(rtree)
        if points not in made and not os.path.exists(points):
            made.add(points)
            if spec.source == "uniform":
                source = ["uniform", "--width", str(spec.width), "--height", str(spec.height)]
            elif spec.source.startswith("USA_"):
                source = ["poi", "--kind", spec.source.removeprefix("USA_")]
            else:
                source = ["dimacs", "--region", spec.source]
            sh([sys.executable, GEN_DATASET] + source + count + ["--seed", str(spec.seed)])
        if not DRY_RUN:
            os.makedirs(os.path.dirname(rtree), exist_ok=True)
        sh([BUILD_RTREE, "--points", points, "--fanout", str(fanout)] + build_args + ["-o", rtree])


# What a cone configuration's build copies from the default build's cache,
# so that its binaries differ from build/'s in the configuration alone.
MIRRORED = ("OptiX_ROOT", "RKNN_FAST_MATH", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER", "CMAKE_CXX_COMPILER",
            "CMAKE_CUDA_HOST_COMPILER")


def check_cone(build_dir, config):
    """Refuse a build directory configured for another cone scene than
    config (faces, growth): no row of a result says which scene its
    binary had, so a run is labelled by what its build is taken to be."""
    cache = {}
    with open(f"{build_dir}/CMakeCache.txt") as f:
        for line in f:
            name, sep, value = line.partition("=")
            if sep:
                cache[name.split(":", 1)[0]] = value.strip()
    try:
        got = (int(cache["RKNN_CONE_SEGMENTS"]), float(cache["RKNN_CONE_GROWTH"]))
    except (KeyError, ValueError):
        got = None
    if got != tuple(config):
        raise SystemExit(f"{build_dir}/ is configured for the cone scene {got} (faces, growth), not {tuple(config)}: "
                         + ("configure it for the default, which every run but a cone configuration's takes it for"
                            if build_dir == "build" else "run.py RUN build configures it"))


def check_pcie():
    """Refuse to measure while a GPU's PCIe link runs below the generation
    both the GPU and the host support. The generation is negotiated when the
    link trains at boot, and it can come up lower than both support. Every
    query's answer crosses the link, so a slower one slows every method. No
    generation is fixed here: nvidia-smi reports what the GPU and the host's
    root port support, and the link must reach the lower of the two, so the
    check holds as it is on any PCIe generation. A GPU not attached over PCIe
    has no link generation to report, and the check then stops the run: on
    such a system, remove its call in main()."""
    query = "pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.gen.hostmax"
    out = subprocess.run(["nvidia-smi", f"--query-gpu=index,{query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        gpu, *gens = (v.strip() for v in line.split(","))
        if len(gens) != 3 or not all(g.isdigit() for g in gens):
            raise SystemExit(f"nvidia-smi gives GPU {gpu}'s {query} as {', '.join(gens)}, not three generations")
        link, gpu_max, host_max = map(int, gens)
        if link < min(gpu_max, host_max):
            raise SystemExit(f"GPU {gpu}'s PCIe link is capped at Gen {link}, where it and the host support Gen "
                             f"{min(gpu_max, host_max)}, so every query would be slower by the copy of its answer. "
                             f"The link is set at boot: reboot until nvidia-smi --query-gpu=pcie.link.gen.max "
                             f"gives {min(gpu_max, host_max)}")


def check_persistence():
    """Warn while a GPU's persistence mode is off. Without it, and with no
    other client (a display) holding the GPU open, the driver tears the GPU
    down after every process and initialises it again for the next, so each
    measured process starts from a device brought up for it. Enabling it
    takes root, so this warns rather than stops (README, Q&A 6)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,persistence_mode", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        gpu, mode = (v.strip() for v in line.split(",", 1))
        if mode != "Enabled":
            print(f"warning: GPU {gpu}'s persistence mode is {mode}, so the driver may initialise it afresh for every "
                  f"process; enable it with sudo nvidia-smi -pm 1, or across reboots (README, Q&A 6)", file=sys.stderr)


def build(selected):
    """Configure and build each selected cone configuration's build
    directory (the default's is build/ itself)."""
    cache = {}
    with open("build/CMakeCache.txt") as f:
        for line in f:
            name, sep, value = line.partition("=")
            if sep:
                cache[name.split(":", 1)[0]] = value.strip()
    source = cache["CMAKE_HOME_DIRECTORY"]
    for name, run in selected.items():
        if run["build"] == "build":
            check_cone("build", run["cone"])
            print(f"skip {name}: the default configuration, build/")
            continue
        faces, growth = run["cone"]
        sh(["cmake", "-S", source, "-B", run["build"], "-DCMAKE_BUILD_TYPE=Release",
            f"-DRKNN_CONE_SEGMENTS={faces}", f"-DRKNN_CONE_GROWTH={growth:g}"]
           + [f"-D{v}={cache[v]}" for v in MIRRORED if v in cache])
        sh(["cmake", "--build", run["build"], "-j", str(os.cpu_count() or 8), "--target", "rknn-optix",
            INDEX_STATS])


def run_index(name, run):
    """One rknn-index-stats process per dataset and structure the run's
    figures draw (index_structures), appending to results/RUN_index.csv; a
    (dataset, structure) is skipped once it has a row there. The cone scene
    is built on the cone method's facility tree, the user side on the user
    tree at USER_INDEX_FANOUT."""
    out = f"results/{name}_index.csv"
    have = collections.defaultdict(set)
    if os.path.exists(out):
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                have[(r["facilities"], r["users"])].add(r["structure"])
    for spec in run["datasets"]:
        if "build" in run:
            fac, _ = trees(spec, CONE_METHOD)
            key, cmd, tree = (stem(fac), ""), f"{run['build']}/{INDEX_STATS}", ["-f", fac]
        else:
            usr = user_index_tree(spec)
            key, cmd, tree = ("", stem(usr)), f"build/{INDEX_STATS}", ["-u", usr]
        for structure in index_structures(run):
            if structure in have[key]:
                skip(f"{structure} {label(spec)} (measured)")
                continue
            sh([cmd, "-s", structure] + tree + ["-o", out])


def run_driver(name, run, phases, named):
    kind = "phases" if phases else "time"
    methods = methods_for(run, kind)
    if not methods:
        message = f"{name}: FIGURES lists no {kind} groups for {run['experiment']}, so it has no methods to run"
        if named:
            raise SystemExit(message + "; list them first")
        print(f"skip {message}")
        return
    out = f"results/{name}{'_phases' if phases else ''}.csv"
    done = newest_runs(out)
    for spec in run["datasets"]:
        for method in methods:
            fac, usr = trees(spec, method)
            if complete(done.get((method, stem(fac), stem(usr)), []), run["ks"], phases):
                skip(f"{method} {label(spec)} (complete)")
                continue
            sh([binary(method, run), "-m", method, "-f", fac, "-u", usr,
                "-k", ",".join(map(str, run["ks"])), "--nq", str(NQ), "--order", ORDER, "-o", out]
               + (["--phases"] if phases else []))


def read_breakdown(path, files, pruners, spec, k, name):
    """-> rows of `pruners` from breakdown file `path` (breakdown_files),
    refusing mismatches in tree stems, k, or query count min(NQ, |F|) (the
    filename omits seed and NQ). Drops rows of other pruners counted on
    different filter fanouts."""
    fac, usr = map(stem, files)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    other = next((r for r in rows if (r["facilities"], r["users"], r["k"]) != (fac, usr, str(k))), None)
    counts = collections.Counter(r["pruner"] for r in rows)
    short = [p for p in pruners if counts[p] != min(NQ, spec.facilities)]
    if other or short:
        raise SystemExit(f"{path} " + (f"was counted on {other['facilities']} and {other['users']} at k = {other['k']}, "
                                       f"not on {fac} and {usr} at k = {k}" if other else
                                       f"has no row for each of the {min(NQ, spec.facilities)} queries for "
                                       f"{', '.join(short)}")
                         + f"; move it aside and run.py {name} breakdown counts it again")
    return [r for r in rows if r["pruner"] in pruners]


def run_breakdown(selected, jobs):
    """Run one rknn-prune-stats process per (run, dataset, k, filter fanout
    pair), writing to a .part file and renaming on success; existing files
    are validated (read_breakdown) and skipped. Uses --nq min(NQ, |F|) since
    rknn-prune-stats rejects --nq > |F|, and its counts are exact per query,
    so one pass gives the same means as whole passes."""
    todo = []
    for name, run in selected.items():
        outdir = f"results/{name}_breakdown"
        for spec in run["datasets"]:
            for k in run["ks"]:
                for file, (fac, usr), pruners in breakdown_files(spec, k):
                    out = f"{outdir}/{file}"
                    if os.path.exists(out):
                        read_breakdown(out, (fac, usr), pruners, spec, k, name)
                        skip(f"{out} (complete)")
                        continue
                    todo.append((out, [PRUNE_STATS, "-f", fac, "-u", usr, "-k", str(k),
                                       "--nq", str(min(NQ, spec.facilities)), "-o", out + ".part"]))

    def one(job):
        out, cmd = job
        print(" ".join(cmd), flush=True)
        if DRY_RUN:
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out + ".part"):
            os.remove(out + ".part")
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{done.stderr}")
        os.rename(out + ".part", out)
        print(f"wrote {out}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in [pool.submit(one, job) for job in todo]:
            future.result()


def check(name):
    """Every (dataset, k, q): each method's newest run gives cuda-scan's hash,
    in every pass over q (a query count above |F| is whole passes). A
    dataset is its two point sets: each method runs on its own filter's
    trees (point_set)."""
    bad = 0
    for path in (f"results/{name}.csv", f"results/{name}_phases.csv"):
        if not os.path.exists(path):
            continue
        hashes = collections.defaultdict(lambda: collections.defaultdict(set))
        for (method, fac, usr), rows in newest_runs(path).items():
            for r in rows:
                hashes[(point_set(fac), point_set(usr), r["k"], r["q"])][method].add(r["hash"])
        mismatched = missing = 0
        for key, by_method in sorted(hashes.items()):
            referee = by_method.get(REFEREE)
            if referee is None or len(referee) != 1:
                missing += 1
                continue
            for method, got in sorted(by_method.items()):
                if got != referee:
                    mismatched += 1
                    print(f"MISMATCH {path} {method} {key}: {sorted(got)} against {sorted(referee)}")
        methods = {m for by_method in hashes.values() for m in by_method}
        print(f"{path}: {len(hashes)} (dataset, k, q) over {len(methods)} methods, "
              f"{mismatched} mismatches, {missing} without one {REFEREE} hash")
        bad += mismatched + missing
    return bad == 0


def main():
    global DRY_RUN
    configured = check_tables()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=["all"] + list(configured))
    ap.add_argument("action", choices=["prepare", "build", "time", "phases", "index", "breakdown", "check"])
    ap.add_argument("-j", "--jobs", type=int, default=1, help="breakdown: processes side by side")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run none")
    args = ap.parse_args()
    DRY_RUN = args.dry_run

    measured = args.action in ("time", "phases", "index", "breakdown")
    if args.run == "all":
        selected = {n: r for n, r in configured.items()
                    if (args.action != "build" or "build" in r) and (not measured or args.action in r["measures"])}
    elif measured and args.action not in configured[args.run]["measures"]:
        raise SystemExit(f"{args.run} does not measure {args.action} (RUNS in experiments.py)")
    elif args.action == "build" and "build" not in configured[args.run]:
        raise SystemExit(f"{args.run} is not a cone configuration (CONE in experiments.py), so it has no build")
    else:
        selected = {args.run: configured[args.run]}
    if not DRY_RUN and args.action != "check" and not all(os.path.exists(b) for b in BINARIES.values()):
        raise SystemExit("run from the directory holding build/, with the binaries built")
    if args.action in ("time", "index") and not DRY_RUN:
        unbuilt = sorted(n for n, r in selected.items()
                         if "build" in r and not os.path.exists(f"{r['build']}/{INDEX_STATS}"))
        if unbuilt:
            raise SystemExit(f"{', '.join(unbuilt)}: not built; run.py RUN build first")
    if args.action in ("time", "phases", "index"):
        # Every binary a measurement takes is of the cone scene its rows
        # will be drawn as: build/ of the default, a configuration's of its own.
        for build_dir, config in dict([("build", CONE_DEFAULT)] + [(r["build"], r["cone"]) for r in selected.values()
                                                                   if "build" in r]).items():
            if not DRY_RUN or os.path.exists(f"{build_dir}/CMakeCache.txt"):
                check_cone(build_dir, config)
        if not DRY_RUN:
            check_pcie()
            check_persistence()
    if measured and not DRY_RUN:
        os.makedirs("results", exist_ok=True)

    if args.action == "prepare":
        prepare(selected)
    elif args.action == "build":
        build(selected)
    elif args.action == "index":
        for name, run in selected.items():
            run_index(name, run)
    elif args.action == "breakdown":
        run_breakdown(selected, args.jobs)
    elif args.action == "check":
        raise SystemExit(0 if all([check(name) for name in selected]) else 1)
    else:
        for name, run in selected.items():
            run_driver(name, run, args.action == "phases", named=args.run != "all")
    if SKIPPED:
        print(f"\nwarning: {len(SKIPPED)} measurement{'s' * (len(SKIPPED) > 1)} skipped as already complete in "
              f"results/, which keeps its old numbers: run.py adds only what is missing. To measure again after a "
              f"code or build change, or for final numbers in one session, move the old outputs out of results/ "
              f"first (README, \"Re-running Experiments\").", file=sys.stderr)


if __name__ == "__main__":
    main()
