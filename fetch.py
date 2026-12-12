"""Download and verify two open-data surfaces and their published previews."""
from hashlib import sha256
from pathlib import Path
import argparse
import requests

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SEGMENTS = ("20260623143441", "20260701183126")
HASHES = (
    (
        "47177b412236b1818ebeb49f7ad8618cc319046ce8ec43cb98b30edad031c613",
        "682ded92608fe7c747d8ec6baf6f5cdbc039be35250c44496e9c76f66a105562",
        "69e201fe33c8ef0be0513b10dcdf27162c14256969caba2392cf4b800f61d332",
        "e317f10753990aac05d053d7cc29ea957bce5e52d61b11d08992736829de4f5d",
        "d1330f92ac76c91fb0ed257e0cecdf478c85ad357dcc11d6cccccd1b3efd8f05",
    ),
    (
        "e99994d1a924f9a677f7f684e7c4a5d618e525287b2582c931875d5e646edef9",
        "fbda2cb942c8d7706af5fc876d75d5916dd6be4e9d062ca14e9833681e52d730",
        "1f61221d202b751e9ddef6e523b3c9dc92af986639444e32cdacc05e85432c7d",
        "a1924721d21e4f0622ac0bead79b02a581f4e1569eb66f851e5a4e689591cd29",
        "bcbcf63e2c4542cb6b5bbf479f19a3f67816f41948b2ccbcc74c7358c5c52f03",
    ),
)


def files(root):
    for segment, hashes in zip(SEGMENTS, HASHES):
        base = BASE + f"PHercParis4/segments/{segment}-w038-045/"
        directory = Path(root) / segment[:8]
        for name, digest in zip(("meta.json", "x.tif", "y.tif", "z.tif"), hashes):
            yield directory/name, base+"mesh/intermediate/tifxyz_normalized/"+name, digest
        key = (f"ink-detection/downsampled/PHercParis4-{segment}-2.4um-0.22m-78keV-"
               "volume-20260411134726-20260417190342-new_canon_autoresearch_recipe-"
               "tile256-stride128-ds8.jpg")
        yield directory/"ink.jpg", base+key, hashes[-1]


def check(root, download=False):
    with requests.Session() as session:
        for path, url, expected in files(root):
            if not path.exists() and download:
                response = session.get(url, timeout=90)
                response.raise_for_status()
                if sha256(response.content).hexdigest() != expected:
                    raise ValueError(f"Upstream file changed: {url}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(response.content)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run fetch.py first.")
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected digest: {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    args = cli.parse_args()
    check(args.data, download=True)
    print("All ten SHA-256 checks passed.")
