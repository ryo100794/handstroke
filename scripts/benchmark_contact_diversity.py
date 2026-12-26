"""Evaluate identified handwriting crops without feeding labels into recognition.

The manifest is a list of records with id, group, label, image, mask and mode
(brush or pen). Paths are relative to --sources; mask is black ink on white.
The image is the corresponding grayscale/color source crop. Only manually
fixed crop boundaries are measured here, not whole-page segmentation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image
import numpy as np
from handstroke.reconstruction import reconstruct_from_label
from handstroke.brush_fit import ordered_contact_review
from handstroke.continuous_geometry import continuous_geometry_review


def evaluate(record, sources, output, indexes, timeout):
    n = str(record["id"])
    if not n.isdecimal():
        raise ValueError("manifest id must be decimal")
    mode = record["mode"]
    if mode not in ("pen", "brush"):
        raise ValueError("contact mode must be pen or brush")
    def path(name):
        result = (sources / record[name]).resolve()
        if sources.resolve() not in result.parents:
            raise ValueError("input path outside sources folder")
        return result
    im = Image.open(path("image"))
    mask_path = path("mask")
    mask = np.asarray(Image.open(mask_path).convert("L")) < 128
    gray = np.asarray(im.convert("L"))
    if gray.shape != mask.shape:
        raise ValueError("mask and image dimensions must agree")
    boxes_path = output / f"box{n}.json"
    boxes_path.write_text(json.dumps([[0, 0, *im.size]]))
    auto_path = output / f"auto{n}.json"
    command = [sys.executable, "-m", "handstroke", str(mask_path),
               "--boxes", str(boxes_path), "--polarity", "dark-ink",
               "--contact-mode", mode, "--output", str(auto_path)]
    for option, value in indexes.items():
        command += [option, str(value)]
    start = time.perf_counter()
    # No label is supplied to the CLI recognition command.
    completed = subprocess.run(command, capture_output=True, text=True,
                               timeout=timeout)
    if completed.returncode:
        raise RuntimeError(completed.stderr[-1000:])
    glyph = json.loads(auto_path.read_text())["glyphs"][0]
    top = [x["char"] for x in glyph.get("candidates", [])]
    label = record["label"]
    geometry = continuous_geometry_review(mask)
    row = dict(record, top=top, auto_status=glyph.get("status"),
               auto_contact_status=glyph.get("contact_review", {}).get("status"),
               auto_top1=label in top[:1], auto_top5=label in top[:5],
               geometry=dict(status=geometry.get("status"),
                             stats=geometry.get("stats", {})))
    try:
        reconstruction = reconstruct_from_label(mask, label, indexes["--archive"])
        contact = ordered_contact_review(
            mask, reconstruction, mode=mode, grayscale=gray,
            dictionary_archive=indexes["--archive"])
        fixed = dict(reconstruction=reconstruction, contact=contact)
        row.update(fixed_supported=reconstruction.get("supported_strokes", 0),
                   fixed_guides=len(reconstruction.get("strokes", [])),
                   fixed_gaps=sum(s.get("gap_count", 0)
                                  for s in reconstruction.get("strokes", [])),
                   fixed_geometry=reconstruction.get("geometry_evidence", {}),
                   fixed_contact_status=contact.get("status"),
                   fixed_duplicates=contact.get("source_repeated_unique_edges", 0),
                   metrics={m["model"]: m["fit_metrics"] for m in contact.get("models", [])})
    except (ValueError, KeyError, FileNotFoundError) as exc:
        # Missing glyph templates do not justify creating an invented stroke.
        fixed = dict(status="fixed_label_review_failed", reason=str(exc))
        row.update(fixed_error=str(exc), fixed_contact_status="unavailable")
    fixed["source_geometry_review"] = geometry
    (output / f"fixed{n}.json").write_text(json.dumps(fixed, ensure_ascii=False))
    row["seconds"] = time.perf_counter() - start
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name in ("archive", "index", "aspect", "ink-index", "geometry-index"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--timeout", type=float, default=120)
    opts = p.parse_args()
    indexes = {"--" + n: getattr(opts, n.replace("-", "_"))
               for n in ("archive", "index", "aspect", "ink-index", "geometry-index")}
    records = json.loads(opts.manifest.read_text())
    ids = [str(r["id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("manifest IDs must be unique")
    opts.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        try:
            row = evaluate(record, opts.sources, opts.output, indexes, opts.timeout)
        except (ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            row = dict(record, error=str(exc), status="review_failed")
        rows.append(row)
        (opts.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(record["id"], record["label"], row.get("top", [])[:5],
              row.get("fixed_supported"), row.get("fixed_guides"), flush=True)


if __name__ == "__main__":
    main()
