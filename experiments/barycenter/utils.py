"""Persistence and reproducibility helpers for the barycenter grid."""
import hashlib
import json
from pathlib import Path


def read_record(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str)+"\n")
    temporary.replace(path)


def fingerprint(settings, case):
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode())
    for gmm in case.inputs:
        for tensor in (gmm.weights, gmm.means, gmm.covariances):
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
