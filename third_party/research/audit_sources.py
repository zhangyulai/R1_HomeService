"""Refresh pinned upstream tree listings, fetching only the commit and tree objects."""

import concurrent.futures
import subprocess
from pathlib import Path
import os
import tempfile
import hashlib
import time
import urllib.parse
import urllib.request

REPOS = [
    "unitreerobotics/unitree_ros",
    "unitreerobotics/unitree_rl_mjlab",
    "unitreerobotics/unitree_mujoco",
    "robocasa/robocasa",
    "kevinzakka/mink",
]
root = Path(__file__).resolve().parent


def fetch_tree(repo):
    base = repo.split("/")[-1]
    commit = (root / (base + ".ref")).read_text().splitlines()[1].split()[0]
    with tempfile.TemporaryDirectory(dir=root) as g:

        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "credential.helper=", *args],
                cwd=g,
                timeout=90,
                env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
            )

        git("init", "--bare", "--quiet")
        git("remote", "add", "origin", "https://github.com/" + repo + ".git")
        git("fetch", "-q", "--no-tags", "--depth=1", "--filter=blob:none", "origin", commit)
        listing = git("ls-tree", "-r", commit)
        if len(listing) < 100 or git("rev-parse", "FETCH_HEAD").strip().decode() != commit:
            raise ValueError(commit)
    path = root / (base + ".tree")
    if path.exists():
        if path.read_bytes() != listing:
            raise ValueError(path)
    else:
        with path.open("xb") as fd:
            fd.write(listing)
    print(base, commit, len(listing.splitlines()), flush=True)


FILES = {
    "unitree_ros": [
        "LICENSE",
        "robots/r1_description/R1.urdf",
        "robots/dexterous_hand_description/dex1_1/dex1_1.urdf",
    ],
    "unitree_mujoco": [
        "LICENSE",
        "unitree_robots/r1/R1_C++.xml",
        "unitree_robots/r1/scene.xml",
        "readme.md",
        "unitree_robots/r1/meshes/waist_yaw_link.STL",
        "unitree_robots/r1/meshes/head_yaw_link.STL",
    ],
    "unitree_rl_mjlab": [
        "LICENSE",
        "src/assets/robots/unitree_r1/xmls/r1.xml",
        "src/assets/robots/unitree_r1/r1_constants.py",
        "src/tasks/velocity/config/r1/__init__.py",
        "src/tasks/velocity/config/r1/env_cfgs.py",
        "src/tasks/velocity/config/r1/rl_cfg.py",
        "deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml",
        "requirements/runtime.in",
        "requirements/runtime.txt",
        "README.md",
    ],
    "mink": ["LICENSE", "pyproject.toml", "src/mink/solve_ik.py", "src/mink/configuration.py"],
    "robocasa": [
        "LICENSE",
        "setup.py",
        "requirements.txt",
        "robocasa/models/fixtures/fridge.py",
        "robocasa/scripts/download_kitchen_assets.py",
    ],
}


def fetch_file(repo, path):
    base = repo.split("/")[-1]
    commit = (root / (base + ".ref")).read_text().splitlines()[1].split()[0]
    f = root / base / path
    if f.resolve() != f:
        raise ValueError(f)
    blobs = {
        entry.split("\t")[1]: entry.split()[2]
        for entry in (root / (base + ".tree")).read_text().splitlines()
    }
    oid = blobs[path]
    url = (
        "https://raw.githubusercontent.com/"
        + repo
        + "/"
        + commit
        + "/"
        + urllib.parse.quote(path)
    )
    if f.is_file():
        data = f.read_bytes()
    else:
        for count in range(3):
            try:
                with urllib.request.urlopen(url, timeout=25) as stream:
                    data = stream.read(16 * 1024**2)
                break
            except OSError:
                if count == 2:
                    raise
                time.sleep(2)
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
        raise ValueError(url)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as fd:
            fd.write(data)
    print(repo, path, len(data), flush=True)


def fetch_blobs():
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(fetch_file, repo, path)
            for repo in REPOS
            for path in FILES[repo.split("/")[-1]]
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch_tree, REPOS))
    fetch_blobs()
