import itertools
import numpy as np
import pandas as pd
from collections import OrderedDict
from os import listdir
from os.path import isfile, join

import matplotlib.pyplot as plt
from typing import Union, Dict, Tuple, List, Any, Optional

import pandas as pd
from os import listdir
from os.path import isfile, join
from typing import Optional, List


def import_dir(
    path: Optional[str] = None,
    file_type: str = "csv",
    file_labels: Optional[List[str]] = None,
    usecols: Optional[Union[List[int], List[str]]] = None,
    sort_files: bool = True,
    flatten_columns: bool = False,
    **read_kwargs,
) -> pd.DataFrame:
    """
    Import all files of a given type from a directory into a single DataFrame.

    Supports multiple columns per file using a MultiIndex:
        (file_label, column_name)

    Args:
        path (str, optional): Directory path containing files.
        file_type (str): File extension to load (e.g. 'csv').
        file_labels (List[str], optional): Labels for each file.
        usecols (list, optional): Columns to read from each file.
        sort_files (bool): Sort files alphabetically before loading.
        flatten_columns (bool): Flatten MultiIndex into single-level columns.
        **read_kwargs: Additional arguments passed to pandas.read_csv().

    Returns:
        pd.DataFrame: Combined DataFrame with MultiIndex or flattened columns.
    """

    if path is None:
        path = input("path: ")

    files = [
        f for f in listdir(path)
        if isfile(join(path, f)) and f.lower().endswith(f".{file_type.lower()}")
    ]

    if not files:
        raise FileNotFoundError("No matching files found in directory.")

    if sort_files:
        files.sort()

    if file_labels is not None and len(file_labels) != len(files):
        raise ValueError("file_labels length must match number of files.")

    frames = []

    for idx, fname in enumerate(files):
        full_path = join(path, fname)
        df = pd.read_csv(full_path, usecols=usecols, **read_kwargs)

        file_label = (
            file_labels[idx]
            if file_labels is not None
            else fname.rsplit(".", 1)[0]
        )

        # Create MultiIndex columns: (file_label, column_name)
        df.columns = pd.MultiIndex.from_product(
            [[file_label], df.columns],
            names=["source", "signal"]
        )

        frames.append(df)

    result = pd.concat(frames, axis=1)

    if flatten_columns:
        result.columns = [
            f"{src}_{sig}" for src, sig in result.columns
        ]

    return result

def read_cst_results(filepath: str) -> dict:
    """
    Read a CST XY Data Exchange Format V2 file and return a dictionary
    mapping each Curvelabel to its (x, y) data arrays.

    Parameters
    ----------
    filepath : str
        Path to the CST results text file.

    Returns
    -------
    dict
        Keys   : Curvelabel strings (e.g. "voltage1 [pb]_(1)")
        Values : dict with keys 'x' and 'y', each a list of floats.

    Example
    -------
    >>> data = read_cst_results("CST_BPM-Response_grp1_15May26.txt")
    >>> labels = list(data.keys())
    >>> print(labels[0])
    voltage1 [pb]_(1)
    >>> x_vals = data[labels[0]]["x"]   # list of floats (time values)
    >>> y_vals = data[labels[0]]["y"]   # list of floats (voltage values)
    """

    results      = {}
    current_label = None
    x_data       = []
    y_data       = []
    in_data_block = False

    # Matches:  Curvelabel  =  <signal name>
    curvelabel_re = re.compile(r"^Curvelabel\s*=\s*(.+)$", re.IGNORECASE)

    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")

            # ── New signal detected ──────────────────────────────────────
            m = curvelabel_re.match(line)
            if m:
                # Save the previous signal before starting a new one
                if current_label is not None and (x_data or y_data):
                    results[current_label] = {"x": x_data, "y": y_data}
                current_label = m.group(1).strip()
                x_data        = []
                y_data        = []
                in_data_block = False
                continue

            # Skip lines before the first Curvelabel (file-level header)
            if current_label is None:
                continue

            # ── Header → data transition ─────────────────────────────────
            # The blank line after the header block marks the start of data
            if not in_data_block:
                if line.strip() == "":
                    in_data_block = True
                continue

            # ── Parse numeric data rows (tab-separated pair) ─────────────
            parts = line.split("\t")
            if len(parts) == 2:
                try:
                    x_data.append(float(parts[0]))
                    y_data.append(float(parts[1]))
                except ValueError:
                    pass  # skip any malformed rows
            elif line.strip() == "":
                pass  # tolerate isolated blank lines within a data block
            else:
                # Non-numeric, non-blank text → likely a header of the next
                # signal; flip back out of data-parsing mode
                in_data_block = False

    # ── Flush the last signal ────────────────────────────────────────────────
    if current_label is not None and (x_data or y_data):
        results[current_label] = {"x": x_data, "y": y_data}

    return results