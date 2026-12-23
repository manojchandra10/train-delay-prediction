"""Small helpers shared by the stage scripts for folders, tables on disk and text summaries."""
import hashlib

import pandas as pd

from . import config


def ensure_folders():
    """Create the output folders if they are missing."""
    for folder in (config.DATA_PROCESSED, config.RESULTS_RAW, config.RESULTS_FIG, config.RESULTS_RAW.parent / "summary"):
        folder.mkdir(parents=True, exist_ok=True)


def sha256(path, chunk=1 << 20):
    """SHA-256 checksum of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def save_table(frame, name, index=False):
    """Write a result table to results/raw and return its path."""
    path = config.RESULTS_RAW / f"{name}.csv"
    frame.to_csv(path, index=index)
    return path


class Summary:
    """Collects the headline tables of one stage and writes them as plain text."""

    def __init__(self, title):
        self.title = title
        self.blocks = []

    def add(self, heading, content):
        if isinstance(content, (pd.DataFrame, pd.Series)):
            with pd.option_context("display.width", 200, "display.max_columns", 40,
                                   "display.max_colwidth", 70, "display.float_format", "{:,.4f}".format):
                content = content.to_string()
        self.blocks.append(f"{heading}\n{content}")
        print(f"\n{heading}\n{content}")

    def write(self, stage_file):
        path = config.RESULTS_RAW.parent / "summary" / f"{stage_file}.txt"
        rule = "=" * 78
        path.write_text(f"{rule}\n{self.title}\n{rule}\n\n" + "\n\n".join(self.blocks) + "\n")
        return path
