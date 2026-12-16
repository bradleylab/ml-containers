"""Verify a SATv2 proposal file against original records and the tree table."""

import csv
import sys
from collections import Counter
from pathlib import Path

import laspy
import numpy as np


def check(source: Path, results: Path) -> None:
    """Reject missing, reordered or altered source records and inconsistent IDs."""
    totals = Counter()
    count = 0
    with laspy.open(source) as a, laspy.open(results / f"{source.stem}_segmented.laz") as b:
        for key in ("point_count", "scales", "offsets"):
            np.testing.assert_array_equal(getattr(a.header, key), getattr(b.header, key))
        # Chunked so peak memory does not scale with the file's point count.
        for x, y in zip(a.chunk_iterator(2398731), b.chunk_iterator(2398731), strict=True):
            for field in a.header.point_format.dimension_names:
                np.testing.assert_array_equal(x[field], y[field], err_msg=field)
            ids = y["PredInstance"]
            if ids.dtype.kind not in "iu" or np.any(ids < 0):
                raise ValueError("Invalid instance ID")
            if not np.isin(y["PredSemantic"], [0, 1, 2]).all():
                raise ValueError("Unexpected semantic code")
            keys, sizes = np.unique(ids[ids > 0], return_counts=True)
            totals.update(dict(zip(keys.tolist(), sizes.tolist(), strict=True)))
            count += len(x)
        if not count or count != a.header.point_count:
            raise ValueError("Incomplete scan")
    table = {}
    with (results / f"{source.stem}_trees.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["tree_id"])
            if key in table:
                raise ValueError("Duplicate tree ID")
            table[key] = int(row["n_points"])
    if table != dict(totals):
        raise ValueError("Tree table does not match instance point counts")
    print(f"Verified {count} points, {len(table)} proposals, {sum(totals.values())} assigned")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
