"""Offline controls. Change only the noun template or preview size on calibration."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import ImageOps

from grounding import Grounder, Subject
from retrieval import Encoder, Index
from verification import subject_gaps


def probe(index, device, records):
    encoder = Encoder(device)
    for record in records:
        noun = record["subject"]["noun"]
        rows = []
        for c in record["candidates"]:
            row, = np.flatnonzero((index.ids == c["video"]) & np.isclose(index.times, c["time"]))
            rows.append(row)
        record["rows"] = rows
        record["gaps"] = {}
        for prompt in ("a photo of a {}.", "a video of a {}.", "{}"):
            gaps = subject_gaps(index, encoder.text(prompt.format(noun)))
            record["gaps"][prompt] = [round(float(gaps[i]), 6) for i in rows]
        print(record["id"], record["gaps"])
    del encoder
    detector = Grounder(device)
    detector.boxes(index.preview(records[0]["rows"][0]), Subject("person"))
    for record in records:
        subject = Subject(**record["subject"])
        times = {}
        for edge in (512, 768):
            ms = []
            for i, c in zip(record["rows"], record["candidates"], strict=True):
                start = perf_counter()
                image = index.preview(i)
                if max(image.size) > edge:
                    image = ImageOps.contain(image, (edge, edge))
                boxes = detector.boxes(image, subject)
                ms.append(round((perf_counter()-start)*1000, 3))
                if edge == 512:
                    c["boxes"] = boxes
            times[str(edge)] = ms
        record["elapsed_ms"] = times
        del record["rows"]
        print(record["id"], times)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--folder", type=Path, default=Path("results/stage3/study"))
    args = parser.parse_args()
    ids = json.loads(Path("evaluation/stage3.json").read_text())["calibration"]
    data = json.loads((args.folder/"evidence.json").read_text())["checks"]
    result = probe(Index.load(args.index), args.device, [r for r in data if r["id"] in ids])
    (args.folder/"probe.json").write_text(json.dumps(result, indent=2)+"\n")
