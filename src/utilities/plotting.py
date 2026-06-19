from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless / CI environments
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parents[2] / "outputs"


def save_and_close(filename: str) -> None:
    """Persist the current figure to outputs/ and release memory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
