"""Pick one clip per person for VFHQ cross-reenactment (FINAL_PROTOCOL.md addendum (h)).

VFHQ clip names are Clip+<video id>+P<person>+C<clip>+F<frames>; two clips with the same video id and person are the
same person, and make_cross.py's neighbour rule could otherwise pair someone with themself. Keeps the first clip
(sorted by name) of each person among the benches that rendered for every arm, and links them into <tmp> so
make_cross.py runs on them unchanged.

    python cross_pairs.py <tmp> <bench>...
"""
import json, re, sys
from pathlib import Path

tmp = Path(sys.argv[1]); tmp.mkdir(parents=True, exist_ok=True)
seen = {}
for b in sorted(Path(p) for p in sys.argv[2:]):
    name = json.loads((b / "meta.json").read_text()).get("vfhq_name", b.name)
    m = re.match(r"^Clip\+(.+)\+P(\d+)\+C\d+\+F", name)
    person = (m.group(1), m.group(2)) if m else name
    if person not in seen:
        seen[person] = b
        (tmp / b.name).symlink_to(b.resolve())
print(f"{len(seen)} people from {len(sys.argv) - 2} clips")
