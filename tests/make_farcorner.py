#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Adversarial point files for ConeScene's ray-length pad (tmax_pad,
src/engine/rt/cone_scene.h): tests/data/farcorner_{fac,usr}_n*_s1.pts in a
60,000,000-wide frame (just under 2^26, where float32 spacing is worst).

Two clusters of users (far corner and near origin). Each user u gets its
own facility q at exact integer distance r (a multiple of 5) and, around u:
    near   distance r - 1 (displaces q; missed if pad too small; groups A, B)
    diag   distance r - 5 along a (3, 4, 5) triple (group A only)
    tie    distance r (strict rule: never displaces)
    out    distance r + 1 (never displaces)
These are only u's own facilities: a cluster's users lie close together, so
other users' facilities are near u too, and u's answers depend on the whole
fixture, not on its group. The tests run every facility as a query and check
it against the CPU scan.
"""
import argparse
import os

W = 60_000_000
OUT = os.path.join(os.path.dirname(__file__), "data")


def cluster(x0, y0, r0, dr, n, users, facilities):
    for i in range(n):
        ux, uy = x0 - 13 * i, y0 - 7 * i
        r = r0 + 5 * dr * i
        s = r // 5
        group = i % 3
        users.append((ux, uy))
        facilities.append((ux, uy + r))                       # q, north
        facilities.append((ux - r, uy))                        # tie
        facilities.append((ux + r + 1, uy))                    # out
        if group in (0, 1):
            facilities.append((ux, uy - (r - 1)))              # near
        if group == 0:
            facilities.append((ux - 3 * (s - 1), uy - 4 * (s - 1)))  # diag


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    users, facilities = [], []
    cluster(58_000_000, 58_000_000, 1_000_000, 200, 90, users, facilities)
    cluster(20_000, 20_000, 1_000, 20, 60, users, facilities)
    for pts in (users, facilities):
        for x, y in pts:
            assert 0 <= x < W and 0 <= y < W, (x, y)
    frame = f"0 0 {W - 1} {W - 1}"
    with open(os.path.join(OUT, f"farcorner_fac_n{len(facilities)}_s1.pts"), "w") as f:
        f.write(f"{len(facilities)} {frame}\n")
        f.writelines(f"{i} {x} {y}\n" for i, (x, y) in enumerate(facilities))
    with open(os.path.join(OUT, f"farcorner_usr_n{len(users)}_s1.pts"), "w") as f:
        f.write(f"{len(users)} {frame}\n")
        f.writelines(f"{i} {x} {y}\n" for i, (x, y) in enumerate(users))
    print(len(facilities), "facilities,", len(users), "users")


if __name__ == "__main__":
    main()
