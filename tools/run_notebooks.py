"""임시 작업 경로에서 데이터 없이 분석 Notebook을 실행합니다."""

import argparse
import asyncio
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def execute_notebooks(timeout: int = 120) -> list[tuple[str, int]]:
    """Notebook 원본을 수정하지 않고 임시 디렉터리에서 모두 실행합니다."""
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if len(notebooks) != 3:
        raise RuntimeError(f"분석 Notebook 3개가 필요합니다. 확인된 수: {len(notebooks)}")

    environment_keys = (
        "HYPERSPECTRAL_REPO_ROOT", "IPYTHONDIR", "JUPYTER_CONFIG_DIR",
        "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR",
    )
    previous_environment = {key: os.environ.get(key) for key in environment_keys}
    completed = []
    try:
        with tempfile.TemporaryDirectory(prefix="hyperspectral-notebooks-") as temporary:
            workdir = Path(temporary)
            runtime_paths = {
                "HYPERSPECTRAL_REPO_ROOT": str(ROOT),
                "IPYTHONDIR": str(workdir / "ipython"),
                "JUPYTER_CONFIG_DIR": str(workdir / "jupyter-config"),
                "JUPYTER_DATA_DIR": str(workdir / "jupyter-data"),
                "JUPYTER_RUNTIME_DIR": str(workdir / "jupyter-runtime"),
            }
            for key, value in runtime_paths.items():
                os.environ[key] = value
                if key != "HYPERSPECTRAL_REPO_ROOT":
                    Path(value).mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            for path in notebooks:
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                client = NotebookClient(
                    notebook,
                    timeout=timeout,
                    allow_errors=False,
                    resources={"metadata": {"path": str(workdir)}},
                )
                client.execute()
                executed = sum(
                    cell.cell_type == "code" and cell.execution_count is not None
                    for cell in notebook.cells
                )
                completed.append((path.name, executed))
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=120, help="셀별 실행 제한 시간(초)")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout은 1 이상이어야 합니다.")
    for name, executed in execute_notebooks(args.timeout):
        print(f"{name}: executed code cells={executed}")


if __name__ == "__main__":
    main()
