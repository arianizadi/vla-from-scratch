"""Download the CC0 lighting and material packs the path-traced re-render uses, and split them into training and
held-out sets (nothing here ships in git: the packs stay on the machine that renders).

  HDRIs      indoor rooms from Poly Haven (CC0), 2k equirectangular .hdr: environment light and background.
  materials  PBR texture sets from ambientCG (CC0), 1K JPG: the bench top (wood, plastic, fabric, leather, marble,
             tiles), the floor (concrete, tiles, carpet, wood) and the arm's metal.

The split is fixed by name (a hash), so that it never depends on the order the APIs list assets in: a quarter of
each kind (HDRIs; bench, floor and metal materials) is held out, never drawn for training, and is what the held-out path-traced evaluation set draws from.

  python -m sim.pickup.pathtrace.fetch_assets --root <assets dir> [--log <datasets.log> --log_prefix render:]

Writes <root>/manifest.json: every asset with its source URL, size, licence and split.
"""

import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

UA = {"User-Agent": "vla-from-scratch-asset-fetch/1.0"}
LICENCE = "CC0-1.0"
HELD_OUT = 0.25

# rooms a robot bench could stand in (workshops, studios, offices, homes); churches, caves, arenas left out
ROOM_WORDS = (
    "workshop", "studio", "office", "kitchen", "lab", "garage", "room", "lounge", "cafe", "warehouse", "shop",
    "loft", "apartment", "interior", "lobby", "hall", "school", "class", "home", "house", "attic", "basement",
    "storage", "corridor", "hangar", "factory", "canteen", "library", "bedroom", "bathroom",
)
SKIP_WORDS = ("church", "cave", "circus", "christmas", "abbey", "chapel", "cinema", "boxing", "bell", "castle",
              "creepy", "abandoned", "burnt", "cyclorama", "underpass", "tunnel")
N_HDRI = 40

# ambientCG categories -> how many sets of each, and what they dress
MATERIALS = {
    "Wood": (10, "bench"),
    "Plastic": (5, "bench"),
    "Fabric": (3, "bench"),
    "Leather": (2, "bench"),
    "Marble": (2, "bench"),
    "Tiles": (4, "floor"),
    "Concrete": (4, "floor"),
    "Carpet": (2, "floor"),
    "Metal": (6, "metal"),
}


def split(entries, key):
    """Mark a quarter of each group (by `key`) held out: the names with the lowest hashes, so that the split depends
    only on the names."""
    groups = {}
    for e in entries:
        groups.setdefault(key(e), []).append(e)
    for group in groups.values():
        ranked = sorted(group, key=lambda e: hashlib.sha256(e["name"].encode()).hexdigest())
        n_test = max(1, round(HELD_OUT * len(group)))
        for i, e in enumerate(ranked):
            e["split"] = "test" if i < n_test else "train"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def get_bytes(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


def pick_hdris():
    names = sorted(get_json("https://api.polyhaven.com/assets?type=hdris&categories=indoor"))
    ok = [n for n in names if any(w in n for w in ROOM_WORDS) and not any(w in n for w in SKIP_WORDS)]
    # a spread over the alphabet, not the first N
    step = max(1, len(ok) / N_HDRI)
    return [ok[int(i * step)] for i in range(min(N_HDRI, len(ok)))]


def pick_materials(category, n):
    q = f"https://ambientcg.com/api/v2/full_json?type=Material&category={category}&sort=Popular&limit=60&include=downloadData"
    found = []
    for a in get_json(q)["foundAssets"]:
        zips = a.get("downloadFolders", {}).get("default", {}).get("downloadFiletypeCategories", {}).get("zip", {})
        for d in zips.get("downloads", []):
            if d["attribute"] == "1K-JPG":
                found.append((a["assetId"], d["downloadLink"], d["size"]))
    return found[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--log", default=None, help="append one line per download to this log")
    ap.add_argument("--log_prefix", default="render:")
    args = ap.parse_args()
    root = Path(args.root)
    (root / "hdri").mkdir(parents=True, exist_ok=True)
    (root / "materials").mkdir(parents=True, exist_ok=True)
    manifest = {"hdri": [], "materials": []}
    log = open(args.log, "a") if args.log else None

    def note(line):
        print(line, flush=True)
        if log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} {args.log_prefix} {line}\n")
            log.flush()

    for name in pick_hdris():
        info = get_json(f"https://api.polyhaven.com/files/{name}")["hdri"]["2k"]["hdr"]
        path = root / "hdri" / f"{name}_2k.hdr"
        if not path.exists() or path.stat().st_size != info["size"]:
            data = get_bytes(info["url"])
            if hashlib.md5(data).hexdigest() != info["md5"]:
                raise RuntimeError(f"{name}: md5 mismatch")
            path.write_bytes(data)
        manifest["hdri"].append(
            dict(name=name, file=str(path.relative_to(root)), url=info["url"], size=info["size"], licence=LICENCE,
                 source="Poly Haven")
        )
    split(manifest["hdri"], lambda e: "hdri")
    total = sum(h["size"] for h in manifest["hdri"])
    n_test = sum(h["split"] == "test" for h in manifest["hdri"])
    note(f"Poly Haven indoor HDRIs, 2k .hdr, {len(manifest['hdri'])} files ({n_test} held out), "
         f"{total / 1e6:.0f} MB, {LICENCE} -> {root / 'hdri'}")

    for category, (n, role) in MATERIALS.items():
        got = 0
        for asset_id, url, size in pick_materials(category, n):
            out = root / "materials" / asset_id
            if not out.exists():
                with zipfile.ZipFile(io.BytesIO(get_bytes(url))) as z:
                    members = [m for m in z.namelist() if m.lower().endswith(".jpg")]
                    out.mkdir()
                    for m in members:
                        (out / Path(m).name).write_bytes(z.read(m))
            maps = {}
            for f in sorted(out.iterdir()):
                for key in ("Color", "Roughness", "NormalGL", "Metalness", "Displacement", "AmbientOcclusion"):
                    if f.stem.endswith("_" + key):
                        maps[key] = str(f.relative_to(root))
            if "Color" not in maps:
                continue
            manifest["materials"].append(
                dict(name=asset_id, category=category, role=role, maps=maps, url=url, size=size, licence=LICENCE,
                     source="ambientCG")
            )
            got += 1
    split(manifest["materials"], lambda e: e["role"])
    total = sum(m["size"] for m in manifest["materials"])
    n_test = sum(m["split"] == "test" for m in manifest["materials"])
    note(f"ambientCG PBR materials, 1K-JPG, {len(manifest['materials'])} sets ({n_test} held out; "
         f"{', '.join(f'{c} {sum(m['category'] == c for m in manifest['materials'])}' for c in MATERIALS)}), "
         f"{total / 1e6:.0f} MB zipped, {LICENCE} -> {root / 'materials'}")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
