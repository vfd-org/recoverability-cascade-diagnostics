"""Configuration schema using Pydantic for validation."""

from typing import Optional, Literal, List, Tuple, Union, Dict
from pydantic import BaseModel, Field


class RunConfig(BaseModel):
    """Run metadata configuration."""
    name: str = Field(default="unnamed_run", description="Name of the run")
    seed: int = Field(default=42, description="Random seed for reproducibility")
    out_dir: str = Field(default="artifacts", description="Output directory")
    tags: List[str] = Field(default_factory=list, description="Tags for this run")


class Burgers1DParams(BaseModel):
    """Parameters for 1D Burgers equation solver."""
    nx: int = Field(default=1024, description="Number of grid points")
    L: float = Field(default=2.0, description="Domain length (in units of pi)")
    nu: float = Field(default=0.01, description="Viscosity")
    init_condition: str = Field(default="sine_mix", description="Initial condition type")
    dealias: bool = Field(default=True, description="Apply dealiasing for spectral method")


class ShellSabraParams(BaseModel):
    """Parameters for Sabra shell model."""
    N: int = Field(default=24, description="Number of shells")
    k0: float = Field(default=1.0, description="Base wavenumber")
    lambda_: float = Field(default=2.0, description="Shell spacing ratio")
    nu: float = Field(default=1e-7, description="Viscosity")
    forcing_amplitude: float = Field(default=1.0, description="Forcing amplitude")
    forcing_shells: List[int] = Field(default=[0, 1], description="Shells with forcing")

    class Config:
        populate_by_name = True


class NS2DParams(BaseModel):
    """Parameters for 2D Navier-Stokes vorticity solver."""
    N: int = Field(default=128, description="Grid resolution (N x N)")
    L: float = Field(default=2.0, description="Domain length (in units of pi)")
    nu: float = Field(default=0.001, description="Viscosity")
    alpha: float = Field(default=0.0, description="Linear drag coefficient")
    forcing_type: str = Field(default="band_limited", description="Forcing type")
    forcing_amplitude: float = Field(default=1.0, description="Forcing amplitude")
    forcing_k_min: int = Field(default=4, description="Minimum forcing wavenumber")
    forcing_k_max: int = Field(default=6, description="Maximum forcing wavenumber")


class ModelConfig(BaseModel):
    """Model configuration."""
    type: Literal["burgers1d", "shell_sabra", "ns2d"] = Field(
        description="Model type"
    )
    params: Dict = Field(default_factory=dict, description="Model-specific parameters")

    def get_typed_params(self) -> Union[Burgers1DParams, ShellSabraParams, NS2DParams]:
        """Return typed parameters based on model type."""
        if self.type == "burgers1d":
            return Burgers1DParams(**self.params)
        elif self.type == "shell_sabra":
            return ShellSabraParams(**self.params)
        elif self.type == "ns2d":
            return NS2DParams(**self.params)
        raise ValueError(f"Unknown model type: {self.type}")


class TimeConfig(BaseModel):
    """Time integration configuration."""
    t0: float = Field(default=0.0, description="Start time")
    t1: float = Field(default=10.0, description="End time")
    dt: float = Field(default=0.001, description="Time step")
    save_stride: int = Field(default=100, description="Save every N steps")


class PerturbationConfig(BaseModel):
    """Perturbation protocol configuration."""
    enabled: bool = Field(default=True, description="Enable perturbation")
    t_inject: float = Field(default=5.0, description="Time of perturbation injection")
    kind: Literal["additive_noise", "spectral_band", "localized_bump"] = Field(
        default="additive_noise", description="Perturbation type"
    )
    amplitude: float = Field(default=0.01, description="Perturbation amplitude")
    band: Optional[Tuple[int, int]] = Field(
        default=None, description="Fourier band for spectral_band perturbation"
    )
    target: Literal["relative", "absolute"] = Field(
        default="relative", description="Amplitude interpretation"
    )
    bump_center: Optional[float] = Field(
        default=None, description="Center for localized_bump"
    )
    bump_width: Optional[float] = Field(
        default=None, description="Width for localized_bump"
    )


class TolerancesConfig(BaseModel):
    """Tolerance configuration for metrics."""
    recovery: float = Field(
        default=0.1, description="Tolerance for recovery detection"
    )


class MetricsConfig(BaseModel):
    """Metrics computation configuration."""
    compute: List[str] = Field(
        default=["recoverability", "energy", "dissipation"],
        description="Metrics to compute"
    )
    norms: List[str] = Field(
        default=["L2"], description="Norms to use"
    )
    tolerances: TolerancesConfig = Field(
        default_factory=TolerancesConfig, description="Tolerances"
    )


class SweepGridConfig(BaseModel):
    """Grid configuration for parameter sweeps."""
    nu: Optional[List[float]] = Field(default=None, description="Viscosity values")
    forcing_amplitude: Optional[List[float]] = Field(
        default=None, description="Forcing amplitude values"
    )
    perturbation_amplitude: Optional[List[float]] = Field(
        default=None, description="Perturbation amplitude values"
    )


class SweepConfig(BaseModel):
    """Parameter sweep configuration."""
    enabled: bool = Field(default=False, description="Enable sweep")
    grid: SweepGridConfig = Field(
        default_factory=SweepGridConfig, description="Sweep grid"
    )
    repeats: int = Field(default=1, description="Number of repeats per grid point")


class RCDConfig(BaseModel):
    """Top-level configuration schema."""
    run: RunConfig = Field(default_factory=RunConfig)
    model: ModelConfig
    time: TimeConfig = Field(default_factory=TimeConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    sweep: SweepConfig = Field(default_factory=SweepConfig)
