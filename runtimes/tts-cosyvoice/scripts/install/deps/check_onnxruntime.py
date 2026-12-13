"""Check whether an existing local venv has an onnxruntime-gpu wheel from a different CUDA variant."""

import json
import sys
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import urldefrag

try:
    from packaging.requirements import Requirement
except ImportError:
    from pip._vendor.packaging.requirements import Requirement

try:
    import tomllib
except ImportError:
    from pip._vendor import tomli as tomllib


def main(
    pyproject_path: str,
    extras: list[str],
    *,
    environment: Mapping[str, str] | None = None,
) -> int:
    project = tomllib.loads(Path(pyproject_path).read_text(encoding="utf-8"))["project"]
    optional = project.get("optional-dependencies", {})
    declared = list(project["dependencies"])
    for extra in extras:
        declared.extend(optional[extra])
    requirements = [
        item
        for item in map(Requirement, declared)
        if item.name == "onnxruntime-gpu"
        and (item.marker is None or item.marker.evaluate(environment))
    ]
    if not requirements:
        return 0
    try:
        installed = distribution("onnxruntime-gpu")
    except PackageNotFoundError:
        return 0
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    direct = next((item for item in requirements if item.url), None)
    if direct is None:
        if origin:
            print(requirements[0])
    else:
        url, fragment = urldefrag(direct.url)
        digest = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
        if origin.get("url") != url or digest != fragment.removeprefix("sha256="):
            print(direct)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
