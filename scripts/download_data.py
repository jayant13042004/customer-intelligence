"""Download the two attributed source files; raw datasets are not committed."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

from customer_intelligence.paths import RAW

TELCO_URL = "https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RETAIL_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
EXPECTED_SHA256 = {
    "Telco-Customer-Churn.csv": "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
    "Online Retail.xlsx": "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d",
}


def verify(path: Path) -> None:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EXPECTED_SHA256[path.name]:
        raise ValueError(f"Checksum mismatch for {path}; check its source or version")


def fetch(url: str, destination: Path) -> None:
    if destination.exists():
        print(f"Already present: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".part")
    try:
        with urlopen(url, timeout=60) as response, temp.open("wb") as target:
            copyfileobj(response, target)
        temp.replace(destination)
    except OSError as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {url}. Download it manually into {destination.parent}.") from exc
    print(f"Downloaded: {destination}")


def main() -> None:
    fetch(TELCO_URL, RAW / "Telco-Customer-Churn.csv")
    verify(RAW / "Telco-Customer-Churn.csv")
    archive = RAW / "online_retail.zip"
    destination = RAW / "Online Retail.xlsx"
    if not destination.exists():
        fetch(RETAIL_URL, archive)
        with ZipFile(archive) as zipped:
            matches = [name for name in zipped.namelist() if name.lower().endswith(".xlsx")]
            if len(matches) != 1:
                raise ValueError(f"Expected one Excel file in {archive}, found {matches}")
            temp = destination.with_suffix(".part")
            with zipped.open(matches[0]) as source, temp.open("wb") as target:
                copyfileobj(source, target)
            temp.replace(destination)
        print(f"Extracted: {destination}")
    verify(destination)
    print("Both source-file checksums verified")


if __name__ == "__main__":
    main()
