# Copyright (c) 2026 Tenindra Abeywickrama, Bojie Shen
# SPDX-License-Identifier: MIT

"""Dataset specs and file naming shared by gen_dataset.py, experiments.py and
run.py:

    data/points/<source>/fac_n<F>_s<seed>.pts -> data/rtree/<source>_fac_n<F>_s<seed>_fanout<B>.rtree
    data/points/<source>/usr_n<U>_s<seed>.pts -> data/rtree/<source>_usr_n<U>_s<seed>_fanout<B>.rtree

A method run pairs one facility and one user .rtree (-f, -u). Including the
fanout lets trees at different fanouts coexist (experiments.FILTER_FANOUTS).
Because facility files depend only on (source, F, seed) and user files only on
(source, U, seed) (gen_dataset.py), sweeps over |F| or |U| share point files
and R-trees automatically. Pair files sharing source (same frame, checked by
the binaries) and seed (disjoint for DIMACS and POI).

Default trees are bulk-loaded; setting pointer_facilities or pointer_users on
a Spec selects the pointer-based R*-tree (rknn-build-rtree --pointer) with
suffix `_ptr` after the fanout so both coexist and stay distinct in CSVs.
"""
from dataclasses import dataclass

# Vertices per DIMACS region, from each USA-road-d.<region>.co header
# ("p aux sp co N"), asserted by gen_dataset.py against the file it reads,
# so the table cannot drift from the data. A held |U| of every vertex the
# facilities leave (experiments.ALL) is N - |F|, so this is what gives that
# count without opening a 700 MB file.
REGION_VERTICES = {
    "NY":   264_346,
    "FLA":  1_070_376,
    "CAL":  1_890_815,
    "E":    3_598_623,
    "CTR":  14_081_816,
    "USA":  23_947_347,
}


# Real points of interest on the USA road network (data/raw/USA_rw_pois,
# the same DIMACS .co format). Every POI is exactly a road vertex -- checked,
# all 302,525 of them across the eight files -- so a POI set is
# a subset of the USA vertex set and pairs with the USA frame. The counts
# are the file's own, asserted by gen_dataset.py against what it reads.
#
# Why they are worth an experiment of their own: they are the only facility
# sets here that are not a uniform sample of something. Over a 512x512 grid
# they occupy two to four times fewer cells than a random road-vertex
# sample of the same size.
POI_FACILITIES = {
    "courthouse":  2_161,
    "university":  3_954,
    "hotel":       8_742,
    "hospital":   11_417,
    "post_office": 21_319,
    "fast_food":  25_069,
    "park":       69_338,
    "school":    160_525,
}

# POI source "USA_<kind>": facilities from the POI set, users from USA road
# vertices with all POIs removed by coordinate (keeping them disjoint). At
# 1e-5 degree up to ten non-POI vertices share a POI's place and are removed
# too, so each pool is up to ten below |V_USA| - |POI|; asserted by
# gen_dataset.py.
POI_USER_POOL = {
    "courthouse":  23_945_186,
    "university":  23_943_393,
    "hotel":       23_938_605,
    "hospital":    23_935_929,
    "post_office": 23_926_023,
    "fast_food":   23_922_274,
    "park":        23_878_003,
    "school":      23_786_812,
}


@dataclass(frozen=True)
class Spec:
    source: str       # DIMACS region ("NY", "FLA", "CAL", "E", "CTR", "USA"), "USA_<kind>" POI, or "uniform"
    facilities: int
    users: int
    seed: int = 1
    width: int = 0    # uniform only: coordinates in [0, width) x [0, height)
    height: int = 0
    pointer_facilities: bool = False  # the facility tree the pointer-based R*-tree, not bulk-loaded
    pointer_users: bool = False       # the user tree likewise

    def source_name(self):
        if self.source == "uniform":
            return f"uniform_{self.width}x{self.height}"
        return self.source

    def facilities_path(self, root="data"):
        return f"{root}/points/{self.source_name()}/fac_n{self.facilities}_s{self.seed}.pts"

    def users_path(self, root="data"):
        return f"{root}/points/{self.source_name()}/usr_n{self.users}_s{self.seed}.pts"

    def facility_build_args(self):
        """-> the rknn-build-rtree options, beyond --fanout, that make this
        spec's facility tree."""
        return ["--pointer"] if self.pointer_facilities else []

    def user_build_args(self):
        """-> the same for its user tree."""
        return ["--pointer"] if self.pointer_users else []

    def facilities_rtree_path(self, fanout, root="data"):
        return (f"{root}/rtree/{self.source_name()}_fac_n{self.facilities}"
                f"_s{self.seed}_fanout{fanout}{'_ptr' if self.pointer_facilities else ''}.rtree")

    def users_rtree_path(self, fanout, root="data"):
        return (f"{root}/rtree/{self.source_name()}_usr_n{self.users}"
                f"_s{self.seed}_fanout{fanout}{'_ptr' if self.pointer_users else ''}.rtree")
