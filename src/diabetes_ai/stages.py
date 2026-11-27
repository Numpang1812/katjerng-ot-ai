"""Explicit stage dependencies for the CLI."""

STAGE_DEPENDENCIES = {
    "audit": (),
    "split": ("audit",),
    "select-features": ("audit", "split"),
    "train": ("audit", "split", "select-features"),
    "tune-policy": ("train",),
    "evaluate": ("tune-policy", "freeze"),
    "predict": ("freeze",),
}
