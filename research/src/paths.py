"""Quản lý đường dẫn tương đối bằng pathlib, tuyệt đối không hardcode đường dẫn ổ đĩa."""

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Tìm thư mục gốc dự án chứa thư mục 'data' và 'research'."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "data").is_dir() and (candidate / "research").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy thư mục gốc dự án từ {current}. "
        "Cần có đồng thời thư mục 'data/' và 'research/'."
    )


PROJECT_ROOT = find_project_root(Path(__file__).resolve())
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV_DIR = DATA_DIR / "raw" / "MERGED_CSV"
DEMO_CSV_PATH = DATA_DIR / "demo" / "demo_traffic.csv"

RESEARCH_DIR = PROJECT_ROOT / "research"
SRC_DIR = RESEARCH_DIR / "src"
NOTEBOOKS_DIR = RESEARCH_DIR / "notebooks"
ARTIFACTS_DIR = RESEARCH_DIR / "artifacts"
RESULTS_DIR = RESEARCH_DIR / "results"
EDA_RESULTS_DIR = RESULTS_DIR / "eda"
RF_RESULTS_DIR = RESULTS_DIR / "random_forest"
FIGURES_DIR = RESEARCH_DIR / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
RF_FIGURES_DIR = FIGURES_DIR / "random_forest"
DOCS_DIR = RESEARCH_DIR / "docs"
TESTS_DIR = RESEARCH_DIR / "tests"


def ensure_output_dirs() -> None:
    """Đảm bảo các thư mục đầu ra đã được tạo."""
    for path in [
        ARTIFACTS_DIR,
        EDA_RESULTS_DIR,
        RF_RESULTS_DIR,
        EDA_FIGURES_DIR,
        RF_FIGURES_DIR,
        DOCS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
