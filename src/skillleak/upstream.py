"""Download the exact author source files used by baseline adapters."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import hashlib
import json
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def download(url, expected, target):
    target = Path(target)
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError("Source checksum differs: " + str(target))
        return
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "SkillLeak-reproduction"}), timeout=30) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    if sha256(data).hexdigest() != expected:
        raise ValueError("Downloaded source checksum differs: " + url)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(target)


def fetch_sources(output, methods):
    output = Path(output).resolve()
    plan = json.loads((ROOT/"configs/baselines/upstream-sources.json").read_bytes())
    rows = [r for r in plan["files"] if r["method"] in methods]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, r["url"], r["sha256"], output/r["target"]) for r in rows]
        for future in futures:
            future.result()
    netclr = []
    for row in rows:
        if row["method"] == "netclr":
            data = (output/row["target"]).read_bytes()
            blob = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if blob != row["blob_sha"]:
                raise ValueError("NetCLR Git blob checksum differs.")
            netclr.append(dict(local_path=str(output/row["target"]), sha256=row["sha256"], blob_sha=blob))
    output.mkdir(parents=True, exist_ok=True)
    if netclr:
        (output/"netclr-manifest.json").write_text(json.dumps(netclr, indent=2)+"\n", encoding="utf8")
    if "oscar" in methods:
        info = plan["oscar"]
        cached = [dict(path=str(output/"oscar"/r["member"]), sha256=r["sha256"]) for r in info["files"]]
        if all(Path(r["path"]).is_file() and sha256(Path(r["path"]).read_bytes()).hexdigest()==r["sha256"]
               for r in cached):
            record = dict(status="verified_and_source_extracted", sources=cached,
                          archive_sha256=info["sha256"])
            (output/"oscar-inspection.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
            print(json.dumps(dict(status="sources_verified", methods=methods, output=str(output))))
            return
        with TemporaryDirectory(prefix="skillleak-oscar-") as temp:
            archive = Path(temp)/"oscar.tar.gz"
            download(info["url"], info["sha256"], archive)
            sources = []
            with tarfile.open(archive, "r:gz") as tar:
                for row in info["files"]:
                    # Read only declared regular files. Do not extract links or arbitrary paths.
                    member = tar.getmember(row["member"])
                    relative = Path(member.name)
                    if not member.isfile() or relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("Unexpected Oscar archive member.")
                    data = tar.extractfile(member).read()
                    if sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError("Oscar source checksum differs: " + member.name)
                    target = output/"oscar"/relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    sources.append(dict(path=str(target), sha256=row["sha256"]))
            record = dict(status="verified_and_source_extracted", sources=sources,
                          archive_sha256=info["sha256"])
            (output/"oscar-inspection.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    print(json.dumps(dict(status="sources_verified", methods=methods, output=str(output))))
