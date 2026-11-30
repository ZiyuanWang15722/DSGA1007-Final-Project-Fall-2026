"""Download failures give a clear error and leave no partial file behind (no network needed)."""
from urllib.error import URLError

import pytest

from src import prediction_features, property_did


def fail_download(url, filename):
    """Stand-in for urlretrieve: write part of the file, then lose the connection."""
    with open(filename, "w") as handle:
        handle.write("partial")
    raise URLError("connection lost")


@pytest.mark.parametrize("module, loader, file", [
    (property_did, property_did.load_pluto, property_did.PLUTO_FILE),
    (prediction_features, prediction_features.load_tract_boundaries, prediction_features.TRACT_FILE),
])
def test_failed_download_raises_clear_error(tmp_path, monkeypatch, module, loader, file):
    monkeypatch.setattr(module, "urlretrieve", fail_download)
    with pytest.raises(RuntimeError, match="download"):
        loader(tmp_path)
    folder = (tmp_path / file).parent
    assert list(folder.iterdir()) == []  # neither the target nor the .part file is left


def test_missing_file_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        property_did.load_pluto(tmp_path, download=False)
