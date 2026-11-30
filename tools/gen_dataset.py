#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Generate facility and user point files, with both counts chosen.

    gen_dataset.py dimacs  --region USA [--facilities F] [--users U] [--seed S]
    gen_dataset.py poi     --kind school [--facilities F] [--users U] [--seed S]
    gen_dataset.py uniform --width W --height H [--facilities F] [--users U] [--seed S]

Writes data/points/<source>/fac_n<F>_s<S>.pts and/or usr_n<U>_s<S>.pts
(datasets.py naming; --root overrides "data"). Give --facilities, --users or
both, then build .rtree files with rknn-build-rtree.

Point file format (src/core/points.cpp):
    <n> <min_x> <min_y> <max_x> <max_y>
    <id> <x> <y>        x n    (integer coordinates in stored units)

Units and frame:
  DIMACS .co coordinates (1e-6 deg) are floor-divided by DIMACS_DIVISOR = 10
  to 1e-5 deg (~1 m) on read (Python // rounds negative longitudes the same
  way as positive ones and preserves frame monotonicity). Coincident vertices
  are kept with their ids (decided by src/core/exact.h) so sampling does not
  depend on rounding. Uniform coordinates are generated in stored units.
  Frame extents must be < MAX_COORDINATE = 2^26 (USA is ~5.8M x 2.4M). The
  header stores the full INPUT frame (all DIMACS vertices, or [0, W-1] x
  [0, H-1]), so any facility and user file from one source shares one frame.

Sampling (each set nested in its larger ones and independent of the other
side's count; dimacs and poi facilities are a prefix and users a suffix, so
the two are disjoint by vertex, though two vertices may share a coordinate
after scaling; uniform sets are not disjoint):
  dimacs   First F and last U vertices of one seeded_permutation(N, S),
           requiring F + U <= N.
  poi      Real POIs on USA roads (data/raw/USA_rw_pois/USA_<kind>.co): first
           F of a seeded permutation of the POI set, and last U of a seeded
           permutation of USA vertices with the WHOLE POI set removed (keeping
           user files dependent only on (kind, U, S)). Writes the USA road
           frame so POI facility files pair with any USA user file.
  uniform  Independent streams ("facilities", "users") in [0, W) x [0, H);
           coincident points are handled by exact.h's tie rule.

No user reordering is done here (rknn-* applies --order at run time).
"""
import argparse
import gzip
import os
import random
import sys

from datasets import POI_FACILITIES, POI_USER_POOL, REGION_VERTICES, Spec

DIMACS_DIVISOR = 10       # millionths of a degree -> 1e-5 degree
MAX_COORDINATE = 1 << 26  # = kMaxCoordinate, src/core/point_set.h


def scale_dimacs(coordinate):
    """Raw DIMACS coordinate (1e-6 degree) -> stored unit (1e-5 degree), floored."""
    return coordinate // DIMACS_DIVISOR


def check_frame(frame):
    """Raise ValueError unless both extents of (min_x, min_y, max_x, max_y)
    are below MAX_COORDINATE, the bound make_point_set enforces."""
    min_x, min_y, max_x, max_y = frame
    if max_x - min_x >= MAX_COORDINATE or max_y - min_y >= MAX_COORDINATE:
        raise ValueError(f"frame {frame} is 2^26 or more wide")


def dimacs_path(region, cache_dir):
    """Locate USA-road-d.<region>.co (or .co.gz) in cache_dir; refuse if absent."""
    co = os.path.join(cache_dir, f"USA-road-d.{region}.co")
    if os.path.exists(co):
        return co
    gz = co + ".gz"
    if os.path.exists(gz):
        return gz
    raise SystemExit(
        f"{region}: missing {co} (or {gz}); run tools/download_data.py or place the file in {cache_dir}/"
    )


def read_dimacs(path):
    """-> [(id, x, y)] from the 'v <id> <x> <y>' lines of a .co or .co.gz file,
    x and y through scale_dimacs."""
    vertices = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("v "):
                _, vid, x, y = line.split()
                vertices.append((int(vid), scale_dimacs(int(x)), scale_dimacs(int(y))))
    return vertices


def uniform_below(rng, n):
    """-> an integer in [0, n) from rng.random() alone.

    Not randrange or _randbelow: Python guarantees that random() reproduces
    its sequence for a given seed, and says nothing about the algorithms
    built on top of it, which have changed before. A released artifact has
    to regenerate the same datasets years from now, so everything here rests
    on the guaranteed part. int(r * n) from a 53-bit float is biased by at
    most n / 2^53 -- about 3e-9 at the largest region, far below anything a
    sample of vertices could show.
    """
    return int(rng.random() * n)


def seeded_permutation(n, seed):
    """Permutation of range(n): the same on every machine and every Python.

    Fisher-Yates written out rather than random.shuffle, for the reason in
    uniform_below. tools/test_gen_dataset.py pins the result, so a change
    here or in Python fails loudly instead of silently reshuffling every
    dataset the experiments use.
    """
    rng  = random.Random(seed)
    perm = list(range(n))
    for i in reversed(range(1, n)):
        j = uniform_below(rng, i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def poi_path(kind, cache_dir):
    """Locate USA_<kind>.co (or .co.gz) in cache_dir/USA_rw_pois; refuse if absent."""
    co = os.path.join(cache_dir, "USA_rw_pois", f"USA_{kind}.co")
    if os.path.exists(co):
        return co
    gz = co + ".gz"
    if os.path.exists(gz):
        return gz
    raise SystemExit(
        f"{kind}: missing {co} (or {gz}); run tools/download_data.py or place the file in "
        f"{os.path.join(cache_dir, 'USA_rw_pois')}/"
    )


def sample_poi(poi_vertices, road_vertices, n_facilities, n_users, seed):
    """-> (facilities, users): the first n_facilities of a permutation of the
    POIs, and the last n_users of a permutation of the road vertices that are
    not POIs. The POI file's own order is whatever it came in, so the
    permutation is what makes a prefix a uniform sample (src/core/queries.h
    takes the first nq facilities as the queries)."""
    if n_facilities > len(poi_vertices):
        raise ValueError(f"{n_facilities} facilities exceed the {len(poi_vertices)} POIs")
    perm = seeded_permutation(len(poi_vertices), seed)
    facilities = [poi_vertices[i] for i in perm[:n_facilities]]

    poi_at = {(v[1], v[2]) for v in poi_vertices}
    pool = [v for v in road_vertices if (v[1], v[2]) not in poi_at]
    if n_users > len(pool):
        raise ValueError(f"{n_users} users exceed the {len(pool)} non-POI vertices")
    perm = seeded_permutation(len(pool), seed)
    users = [pool[i] for i in perm[len(pool) - n_users:]] if n_users else []
    return facilities, users


def sample_dimacs(vertices, n_facilities, n_users, seed):
    """-> (facilities, users): first n_facilities and last n_users vertices of
    seeded_permutation(len(vertices), seed). Either count may be 0."""
    n = len(vertices)
    if n_facilities + n_users > n:
        raise ValueError(f"{n_facilities} facilities + {n_users} users exceed the {n} vertices")
    perm = seeded_permutation(n, seed)
    facilities = [vertices[i] for i in perm[:n_facilities]]
    users = [vertices[i] for i in perm[n - n_users:]] if n_users else []
    return facilities, users


def generate_uniform(n, width, height, seed, stream):
    """-> n points [(id, x, y)] uniform in [0, width) x [0, height); `stream`
    ("facilities" or "users") selects an independent generator for the seed."""
    rng = random.Random(f"{seed}:{stream}")  # a str seed is hashed deterministically
    return [(i, uniform_below(rng, width), uniform_below(rng, height)) for i in range(n)]


def dimacs_frame(vertices):
    """-> (min_x, min_y, max_x, max_y) over ALL of the DIMACS file's vertices,
    not just the sampled ones."""
    xs = [v[1] for v in vertices]
    ys = [v[2] for v in vertices]
    return (min(xs), min(ys), max(xs), max(ys))


def uniform_frame(width, height):
    """-> (0, 0, width - 1, height - 1): the generation window, inclusive."""
    return (0, 0, width - 1, height - 1)


def write_points(path, points, frame):
    """Write the point file format above (frame = (min_x, min_y, max_x, max_y)),
    creating directories as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{len(points)} {frame[0]} {frame[1]} {frame[2]} {frame[3]}\n")
        f.writelines(f"{vid} {x} {y}\n" for vid, x, y in points)
    print(f"wrote {path}: {len(points)} points, frame {frame}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--facilities", type=int, default=None, help="number of facilities")
    common.add_argument("--users", type=int, default=None, help="number of users")
    common.add_argument("--seed", type=int, default=1)
    common.add_argument("--root", default="data", help="data root (datasets.py naming)")

    d = sub.add_parser("dimacs", parents=[common], help="sample from a DIMACS road network")
    d.add_argument("--region", required=True,
                   choices=["NY", "BAY", "COL", "FLA", "NW", "NE", "CAL", "LKS", "E", "W", "CTR", "USA"])
    d.add_argument("--cache", default="data/raw", help="where raw DIMACS .co/.co.gz files are kept")

    p = sub.add_parser("poi", parents=[common], help="real POIs on the USA road network")
    p.add_argument("--kind", required=True, choices=sorted(POI_FACILITIES))
    p.add_argument("--cache", default="data/raw", help="where raw .co/.co.gz files are kept")

    u = sub.add_parser("uniform", parents=[common], help="uniform random integer points")
    u.add_argument("--width", type=int, required=True)
    u.add_argument("--height", type=int, required=True)

    args = ap.parse_args()
    if args.facilities is None and args.users is None:
        ap.error("give --facilities, --users or both")
    n_fac = args.facilities or 0
    n_usr = args.users or 0

    if args.source == "dimacs":
        vertices = read_dimacs(dimacs_path(args.region, args.cache))
        # datasets.REGION_VERTICES is what gives |U| for a run with every
        # remaining vertex a user; it must equal what this file actually holds.
        known = REGION_VERTICES.get(args.region)
        if known is not None and known != len(vertices):
            raise SystemExit(f"{args.region}: the file has {len(vertices)} vertices, "
                             f"datasets.REGION_VERTICES says {known}; fix the table")
        spec = Spec(args.region, n_fac, n_usr, seed=args.seed)
        frame = dimacs_frame(vertices)
        check_frame(frame)
        facilities, users = sample_dimacs(vertices, n_fac, n_usr, args.seed)
    elif args.source == "poi":
        poi_vertices = read_dimacs(poi_path(args.kind, args.cache))
        known = POI_FACILITIES.get(args.kind)
        if known is not None and known != len(poi_vertices):
            raise SystemExit(f"{args.kind}: the file has {len(poi_vertices)} POIs, "
                             f"datasets.POI_FACILITIES says {known}; fix the table")
        road = read_dimacs(dimacs_path("USA", args.cache))
        # datasets.POI_USER_POOL is what gives |U| for a run with every user
        # there is; it must be the pool sample_poi draws the users from.
        poi_at = {(v[1], v[2]) for v in poi_vertices}
        pool = sum((v[1], v[2]) not in poi_at for v in road)
        if POI_USER_POOL.get(args.kind) != pool:
            raise SystemExit(f"{args.kind}: {pool} road vertices are at no POI's place, "
                             f"datasets.POI_USER_POOL says {POI_USER_POOL.get(args.kind)}; fix the table")
        source = f"USA_{args.kind}"
        spec = Spec(source, n_fac, n_usr, seed=args.seed)
        # The USA road frame, not the POIs' own box, so these pair with any
        # USA user file; and it is the frame the users come from anyway.
        frame = dimacs_frame(road)
        check_frame(frame)
        facilities, users = sample_poi(poi_vertices, road, n_fac, n_usr, args.seed)
    else:
        spec = Spec("uniform", n_fac, n_usr, seed=args.seed, width=args.width, height=args.height)
        frame = uniform_frame(args.width, args.height)
        check_frame(frame)
        facilities = generate_uniform(n_fac, args.width, args.height, args.seed, "facilities")
        users = generate_uniform(n_usr, args.width, args.height, args.seed, "users")

    if args.facilities is not None:
        write_points(spec.facilities_path(args.root), facilities, frame)
    if args.users is not None:
        write_points(spec.users_path(args.root), users, frame)


if __name__ == "__main__":
    main()
