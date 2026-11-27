"""Record exact project dependency closure, not unrelated base-environment tools."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Compare installed versions with saved record")
    parser.add_argument("--demo", action="store_true", help="Use the separate optional demo lock and environment record")
    args = parser.parse_args()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = (
        project["project"]["dependencies"]
        + project["project"]["optional-dependencies"]["test"]
        + project["build-system"]["requires"]
    )
    if args.demo:
        requirements += project["project"]["optional-dependencies"]["demo"]
    pending = list(requirements)
    versions = {}
    while pending:
        requirement = Requirement(pending.pop())
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        installed = metadata.version(name)
        if requirement.specifier and installed not in requirement.specifier:
            raise SystemExit(f"Unsatisfied requirement {requirement}: installed {installed}")
        if name in versions:
            continue
        versions[name] = installed
        pending.extend(metadata.requires(name) or [])
    versions = dict(sorted(versions.items()))
    lock = "# Exact installed project runtime, test, build dependency closure.\n"
    lock += "# Verified on Windows with Python 3.14.7; artifact availability on fresh machines unverified.\n"
    lock += "\n".join(f"{name}=={version}" for name, version in versions.items()) + "\n"
    record = {
        "record_version": "1.0.0",
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_version": project["project"]["version"],
        "packages": versions,
        "requirements_lock_sha256": hashlib.sha256(lock.encode()).hexdigest(),
        "environment_strategy": "project venv with system-site-packages; inherited scientific packages",
        "fresh_environment_reproduction_verified": False,
    }
    lock_path = ROOT / ("requirements-demo.lock" if args.demo else "requirements.lock")
    record_path = ROOT / ("reports/environment-demo.json" if args.demo else "reports/environment.json")
    if args.check:
        existing = json.loads(record_path.read_text(encoding="utf-8"))
        if existing["packages"] != versions or existing["python"] != record["python"]:
            raise SystemExit("Installed versions differ from saved environment record")
        if lock_path.read_text(encoding="utf-8") != lock:
            raise SystemExit("Lock content differs from installed dependency closure")
        print(f"Environment verified: {len(versions)} exact dependency versions")
        return
    encoded = json.dumps(record, indent=2, sort_keys=True) + "\n"
    for path, content in ((lock_path, lock), (record_path, encoded)):
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Refusing to replace existing record: {path}; review changes explicitly")
        path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Recorded {len(versions)} dependency versions")


if __name__ == "__main__":
    main()
