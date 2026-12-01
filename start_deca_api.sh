#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DECA_ENV="${HOME}/.cache/dermavision/deca-venv"
DECA_PYTHON="${DECA_ENV}/bin/python"

export VIRTUAL_ENV="${DECA_ENV}"
export PATH="${DECA_ENV}/bin:${PATH}"

if [[ ! -x "${DECA_PYTHON}" ]]; then
  printf 'DECA Python environment is missing: %s\n' "${DECA_PYTHON}" >&2
  printf 'Create the environment only if it has never been installed, then install from:\n' >&2
  printf '  "%s" -m pip install -r "%s/requirements-deca.txt"\n' \
    "${DECA_PYTHON}" "${PROJECT_DIR}" >&2
  exit 1
fi

if ! "${DECA_PYTHON}" - "${DECA_ENV}" <<'PY'
import importlib
import os
from pathlib import Path
import shutil
import sys

environment = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != environment:
    print(
        f"Expected the dedicated DECA environment {environment}, "
        f"but Python is using {sys.prefix}.",
        file=sys.stderr,
    )
    raise SystemExit(1)

failures = []
for module in (
    "fastapi",
    "uvicorn",
    "cv2",
    "mediapipe",
    "numpy",
    "torch",
    "torchvision",
    "yaml",
    "scipy",
    "skimage",
    "yacs",
    "kornia",
    "trimesh",
):
    try:
        importlib.import_module(module)
    except Exception as exc:
        failures.append(f"{module}: {type(exc).__name__}: {exc}")

ninja = Path(sys.executable).parent / "ninja"
active_ninja = shutil.which("ninja")
if (
    not os.access(ninja, os.X_OK)
    or active_ninja is None
    or Path(active_ninja).resolve() != ninja.resolve()
):
    failures.append(
        f"expected Ninja from the DECA environment at {ninja}; "
        f"PATH resolved it to {active_ninja or 'nothing'}"
    )

if failures:
    print(
        "DECA environment is incomplete. Install with "
        f"{sys.executable} -m pip install -r requirements-deca.txt:",
        file=sys.stderr,
    )
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    raise SystemExit(1)
PY
then
  exit 1
fi

cd "${PROJECT_DIR}"
exec "${DECA_PYTHON}" -m uvicorn main:app "$@"
