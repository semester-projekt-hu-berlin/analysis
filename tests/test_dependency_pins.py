"""Workflows install only from hashed locks (supply chain: the jobs hold the Firestore and LLM secrets)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKS = [
    "requirements.txt",
    "requirements-flair.txt",
    "requirements-jobs.txt",
    "requirements-dev.txt",
    "requirements-torch.txt",
]


def pip_installs() -> list[tuple[str, str]]:
    return [
        (wf.name, line.strip())
        for wf in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
        for line in wf.read_text().splitlines()
        if "pip install" in line
    ]


def test_workflows_install_only_from_hashed_locks():
    installs = pip_installs()
    assert installs
    for wf, line in installs:
        cmd = line.removeprefix("- run:").strip()
        lock = r'("\$lock"|requirements[\w-]*\.txt)'
        assert re.fullmatch(r"pip install --require-hashes --no-deps -r " + lock, cmd), (wf, line)


def test_locks_pin_and_hash_every_package():
    for name in LOCKS:
        text = (ROOT / name).read_text()
        text = re.sub(r"(?m)^--index-url \S+\n", "", text)
        reqs = re.split(r"\n(?=[A-Za-z])", "\n" + re.sub(r"(?m)^\s*#.*\n", "", text))
        reqs = [r for r in reqs if r.strip()]
        assert reqs, name
        for req in reqs:
            head = req.split()[0]
            assert re.fullmatch(r"[\w.-]+==[\w.+-]+", head), (name, head)
            assert "--hash=sha256:" in req, (name, head)


def test_torch_is_pinned_to_the_cpu_index():
    for name in ["requirements-torch.in", "requirements-torch.txt"]:
        lines = [
            ln.strip()
            for ln in (ROOT / name).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        assert lines[0] == "--index-url https://download.pytorch.org/whl/cpu", name
        assert re.fullmatch(r"torch==[\d.]+\+cpu( \\)?", lines[1]), name
    assert all(ln.startswith("--hash=sha256:") for ln in lines[2:]), lines
