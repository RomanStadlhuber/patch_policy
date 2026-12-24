"""Build the parts of a training run."""


def is_diffusion(cfg) -> bool:
    """True for the Diffusion Policy, False for VQ-BeT."""
    return "diffusion" in cfg.model["_target_"]
