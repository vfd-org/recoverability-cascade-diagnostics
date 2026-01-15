"""Run registry for tracking experiments and ensuring reproducibility."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .schema import RCDConfig


def get_git_commit() -> str | None:
    """Get current git commit hash if available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()[:8]
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def get_package_versions() -> dict[str, str]:
    """Get versions of key packages."""
    versions = {}
    for pkg in ["numpy", "scipy", "matplotlib", "pydantic", "pyyaml"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def generate_run_id(config: RCDConfig) -> str:
    """Generate a unique run ID from timestamp and config hash."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_str = json.dumps(config.model_dump(), sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:8]
    return f"{timestamp}_{config_hash}"


class RunRegistry:
    """Manages run folders and metadata for reproducibility."""

    def __init__(self, config: RCDConfig):
        self.config = config
        self.run_id = generate_run_id(config)
        self.run_dir = Path(config.run.out_dir) / "runs" / self.run_id
        self.figures_dir = Path(config.run.out_dir) / "figures"

    def setup(self) -> Path:
        """Create run directory and save initial metadata."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        # Save config used
        config_path = self.run_dir / "config_used.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self.config.model_dump(), f, default_flow_style=False)

        # Save metadata
        meta = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "python_version": sys.version,
            "platform": platform.platform(),
            "git_commit": get_git_commit(),
            "package_versions": get_package_versions(),
            "seed": self.config.run.seed,
        }
        meta_path = self.run_dir / "meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        return self.run_dir

    def save_results(self, results: dict[str, Any]) -> None:
        """Save results summary to JSON."""
        results_path = self.run_dir / "results.json"

        # Convert any non-serializable types
        def convert(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            if hasattr(obj, "__dict__"):
                return str(obj)
            return obj

        serializable = json.loads(
            json.dumps(results, default=convert)
        )

        with open(results_path, "w") as f:
            json.dump(serializable, f, indent=2)

    def get_array_path(self, name: str = "arrays") -> Path:
        """Get path for saving numpy arrays."""
        return self.run_dir / f"{name}.npz"

    def get_figure_path(self, name: str) -> Path:
        """Get path for saving figures."""
        return self.figures_dir / f"{name}.png"


def load_config(config_path: str | Path) -> RCDConfig:
    """Load and validate configuration from YAML file."""
    with open(config_path) as f:
        raw_config = yaml.safe_load(f)
    return RCDConfig(**raw_config)
