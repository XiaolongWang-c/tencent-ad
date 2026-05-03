#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import orjson


_TENCENT_PYPI_INDEX_URL = "https://mirrors.cloud.tencent.com/pypi/simple/"


def _default_bundle_workdir(script_dir: Path, code_package: Path) -> Path:
    package_stat = code_package.stat() if code_package.exists() else None
    cache_source = "::".join(
        (
            str(script_dir.resolve()),
            str(code_package.resolve(strict=False)),
            str(package_stat.st_mtime_ns) if package_stat is not None else "missing",
            str(package_stat.st_size) if package_stat is not None else "missing",
        )
    )
    cache_key = hashlib.sha256(cache_source.encode("utf-8")).hexdigest()[:16]
    user_cache_path = os.environ.get("USER_CACHE_PATH")
    if user_cache_path:
        return Path(user_cache_path).expanduser() / "taac2026_infer_bundle" / cache_key
    raise RuntimeError("USER_CACHE_PATH is required unless TAAC_BUNDLE_WORKDIR is set")


def _extract_code_package(package_path: Path, workdir: Path) -> Path:
    project_dir = workdir / "project"
    if os.environ.get("TAAC_FORCE_EXTRACT") == "1" or not (project_dir / "pyproject.toml").exists():
        if project_dir.exists():
            shutil.rmtree(project_dir)
        workdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(package_path) as archive:
            archive.extractall(workdir)
    return project_dir


def _read_manifest(manifest_path: Path) -> dict[str, object]:
    if not manifest_path.exists():
        return {}
    with manifest_path.open("rb") as handle:
        return orjson.loads(handle.read())


def _split_env_words(name: str) -> list[str]:
    value = os.environ.get(name, "")
    if not value:
        return []
    return shlex.split(value)


def _should_install_project_pip_dependencies() -> bool:
    if os.environ.get("TAAC_SKIP_PIP_INSTALL") == "1":
        return False
    install_project_deps = os.environ.get("TAAC_INSTALL_PROJECT_DEPS")
    if install_project_deps is not None:
        return install_project_deps != "0"
    return True


def _install_project_pip_dependencies(project_dir: Path) -> None:
    if not _should_install_project_pip_dependencies():
        return
    extras = _split_env_words("TAAC_BUNDLE_PIP_EXTRAS")
    target = "."
    if extras:
        target = f".[{','.join(extras)}]"

    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    index_url = os.environ.get("TAAC_PIP_INDEX_URL", _TENCENT_PYPI_INDEX_URL)
    if index_url:
        command.extend(["-i", index_url])
    command.extend(_split_env_words("TAAC_PIP_EXTRA_ARGS"))
    command.append(target)

    print("Installing TAAC project dependencies from pyproject.toml", file=sys.stderr)
    subprocess.check_call(command, cwd=project_dir)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    code_package = Path(os.environ.get("TAAC_CODE_PACKAGE", str(script_dir / "code_package.zip"))).expanduser()
    workdir = Path(
        os.environ.get(
            "TAAC_BUNDLE_WORKDIR",
            str(_default_bundle_workdir(script_dir, code_package)),
        )
    ).expanduser()
    if not code_package.is_file():
        raise FileNotFoundError(f"code_package.zip not found: {code_package}")

    project_dir = _extract_code_package(code_package, workdir)
    manifest = _read_manifest(project_dir / ".taac_inference_manifest.json")
    _install_project_pip_dependencies(project_dir)
    default_experiment = manifest.get("bundled_experiment_path")
    if isinstance(default_experiment, str) and default_experiment and "TAAC_EXPERIMENT" not in os.environ:
        os.environ["TAAC_EXPERIMENT"] = default_experiment

    sys.path.insert(0, str(project_dir))
    sys.path.insert(0, str(project_dir / "src"))
    os.chdir(project_dir)

    from taac2026.application.evaluation.infer import main as packaged_main

    packaged_main()


if __name__ == "__main__":
    main()
