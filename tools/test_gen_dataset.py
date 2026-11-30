#!/usr/bin/env python3
# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Known answers for the sampling, so a dataset can never change silently.

Every facility and user set the experiments use comes from
gen_dataset.seeded_permutation, and the uniform sets from generate_uniform.
Both rest on random.Random(seed).random(), which Python guarantees to
reproduce for a given seed; the helpers built on it (shuffle, randrange)
are implementation details Python is free to change, and has changed. The
values below were recorded under CPython 3.12.3.

A failure here means regenerating the data would no longer give the sets
that were measured. It is not a licence to update the expected values:
either the sampling changed by mistake, or it changed on purpose and every
dataset has to be regenerated and every experiment re-run.
"""
import sys

from gen_dataset import generate_uniform, sample_dimacs, seeded_permutation

EXPECTED_PERM_20_1 = [18, 11, 5, 15, 17, 19, 12, 14, 3, 8, 0, 1, 10, 9, 6, 7, 4, 13, 16, 2]
EXPECTED_PERM_8_7 = [5, 4, 6, 7, 0, 3, 1, 2]
EXPECTED_UNIFORM = [(0, 375, 275), (1, 601, 377), (2, 510, 891)]


def check(what, got, want):
    if got != want:
        print(f"FAIL {what}\n  got  {got}\n  want {want}")
        return 1
    print(f"ok   {what}")
    return 0


def check_true(what, ok):
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    return 0 if ok else 1


def main():
    failures = 0
    failures += check("seeded_permutation(20, 1)", seeded_permutation(20, 1), EXPECTED_PERM_20_1)
    failures += check("seeded_permutation(8, 7)", seeded_permutation(8, 7), EXPECTED_PERM_8_7)
    failures += check("generate_uniform(3, 1000, 1000, 1, 'facilities')",
                      generate_uniform(3, 1000, 1000, 1, "facilities"), EXPECTED_UNIFORM)

    # What src/core/queries.h depends on: the facility sets of different |F|
    # nest, so the first nq of any of them are the same points, and a |F|
    # sweep does not move its own query set.
    vertices = [(i, i * 3 % 997, i * 7 % 991) for i in range(500)]
    small, _ = sample_dimacs(vertices, 10, 0, 1)
    large, _ = sample_dimacs(vertices, 100, 0, 1)
    failures += check_true("facility sets nest across |F|", large[:10] == small)

    # And facilities stay clear of users, which is why the counts are capped.
    facs, usrs = sample_dimacs(vertices, 100, 300, 1)
    failures += check_true("facilities and users disjoint",
                           not ({v[0] for v in facs} & {v[0] for v in usrs}))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
