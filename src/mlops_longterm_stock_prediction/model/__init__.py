# On macOS, importing lightgbm before torch loads two OpenMP runtimes and the
# process segfaults in the first torch op; torch first is safe on every platform.
try:
    import torch  # noqa: F401
except ImportError:
    pass
