"""Resolve PIC settings from the experiment configuration."""

from dataclasses import dataclass


@dataclass
class PICParams:
    lam: tuple = (20.0, 200.0, 200.0)
    s_max: float = 10.0
    s0: float = 10.0
    delta_s_frac: float = 0.1
    delta_z: float = 0.01
    eta: float = 1e-06
    step: str = "quintic"
    decomposition: str = "none"

    def validate(self) -> None:
        if len(self.lam) != 3 or min(self.lam) < 0:
            raise ValueError("lambda must be 3 non-negative values")
        if not 0.0 < self.s0 <= self.s_max:
            raise ValueError(f"need 0 < s0 <= s_max, got s0={self.s0}, s_max={self.s_max}")
        if self.decomposition != "none":
            raise NotImplementedError(
                f"decomposition '{self.decomposition}' is not implemented in this step; only 'none' (f_C = 0, f_R = f)"
            )

    @classmethod
    def from_cfg(cls, c: dict) -> "PICParams":
        p = cls(
            lam=tuple((float(x) for x in c["lambda"])),
            s_max=float(c["s_max"]),
            s0=float(c["s0"]),
            delta_s_frac=float(c["delta_s_frac"]),
            delta_z=float(c["delta_z"]),
            eta=float(c["eta"]),
            step=str(c["step"]),
            decomposition=str(c["decomposition"]),
        )
        p.validate()
        return p


@dataclass(frozen=True)
class PICSettings:
    params: PICParams
    null_d_q: float
    clip: bool
    use_f: bool
    gravity_comp: str
    joint_friction_feedforward: dict[str, bool] | None

    @classmethod
    def from_cfg(cls, config):
        params = PICParams.from_cfg(config)
        null_space = config["null_space"]
        clip = config["torque_limit"]["clip"]
        use_f = config["use_f"]
        for value, label in ((use_f, "use_f"), (clip, "torque_limit.clip"),
                             (null_space["enabled"], "null_space.enabled")):
            if not isinstance(value, bool):
                raise ValueError(f"pic.{label} must be a boolean")
        return cls(
            params=params,
            null_d_q=float(null_space["d_q"]) if null_space["enabled"] else 0.0,
            clip=clip,
            use_f=use_f,
            gravity_comp=config["gravity_comp"],
            joint_friction_feedforward=config["joint_friction_feedforward"],
        )
