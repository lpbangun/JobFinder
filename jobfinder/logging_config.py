import logging


def setup_logging(verbose: bool = False) -> None:
    """Configure application-wide logging.

    Parameters
    ----------
    verbose:
        When *True* the root logger is set to DEBUG; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Silence noisy third-party libraries.
    for name in (
        "httpx",
        "httpcore",
        "sentence_transformers",
        "urllib3",
        "filelock",
        "huggingface_hub",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
