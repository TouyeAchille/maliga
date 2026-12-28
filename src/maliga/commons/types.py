"""x"""

from pathlib import Path
from typing import TypeAlias
from cloudpathlib import CloudPath
from collections.abc import Iterable

class DatasetSourcePath:
    """Dataset type definitions."""

    Source_Path: TypeAlias =  str | CloudPath | Path | Iterable[str | Path | CloudPath]

