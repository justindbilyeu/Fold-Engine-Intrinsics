"""Cryptographic hashing for provenance."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict


def hash_file(file_path: Path) -> str:
    """Compute SHA-256 hash of a file.

    Args:
        file_path: Path to file

    Returns:
        Hex digest of SHA-256 hash
    """
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def hash_dict(data: Dict[str, Any]) -> str:
    """Compute SHA-256 hash of a dictionary.

    Args:
        data: Dictionary to hash

    Returns:
        Hex digest of SHA-256 hash
    """
    json_str = json.dumps(data, sort_keys=True)
    return hashlib.sha256(json_str.encode()).hexdigest()


def hash_directory(dir_path: Path, pattern: str = "**/*") -> str:
    """Compute combined hash of all files in directory.

    Args:
        dir_path: Directory path
        pattern: Glob pattern for files

    Returns:
        Hex digest of combined hash
    """
    sha256 = hashlib.sha256()

    for file_path in sorted(dir_path.glob(pattern)):
        if file_path.is_file():
            file_hash = hash_file(file_path)
            sha256.update(file_hash.encode())

    return sha256.hexdigest()
