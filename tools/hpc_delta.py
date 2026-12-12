"""Compare two package trees without Git on the target. Only 'apply' writes there."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tempfile

PACKAGES = ("mat-core", "mlip-kit")


def allowed(name):
    path = PurePosixPath(name)
    parts = path.parts
    if (name != str(path) or ".." in parts or "\\" in name or len(parts) < 2
            or parts[0] not in PACKAGES):
        return False
    if parts[1:] == ("pyproject.toml",):
        return True
    return (len(parts) >= 3 and parts[1] in ("src", "tests")
            and path.suffix in (".py", ".json", ".sh")
            and not any(p.startswith(".") for p in parts))


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def scan(root):
    result = {}
    for package in PACKAGES:
        base = root / package
        if not (base / "pyproject.toml").is_file():
            raise ValueError(f"Missing package at {base}")
        for folder, dirs, files in os.walk(base, onerror=raise_error):
            current = Path(folder)
            if current == base:
                dirs[:] = [d for d in dirs if d in ("src", "tests")]
            if current.is_symlink() or any((current / d).is_symlink() for d in dirs):
                raise ValueError(f"Linked directory under {current}")
            for f in files:
                path = current / f
                name = path.relative_to(root).as_posix()
                if allowed(name):
                    if path.is_symlink() or not path.is_file():
                        raise ValueError(name)
                    result[name] = digest(path.read_bytes())
    return result


def raise_error(error):
    raise error


def delta(root, before, target):
    after = scan(root)
    extras = before.keys() - after.keys()
    if extras:
        raise ValueError(f"Review remote-only files separately: {sorted(extras)}")
    changes = {}
    for name in sorted(after):
        if before.get(name) != after[name]:
            changes[name] = (root / name).read_bytes().replace(b"\r\n", b"\n").decode()
    return dict(target=target, before=before, after=after, changes=changes)


def install(root, bundle, write=False):
    current = scan(root)
    before, after = bundle["before"], bundle["after"]
    changes = bundle["changes"]
    if not current.keys() <= after.keys() or not before.keys() <= after.keys():
        raise ValueError("Unplanned paths or deletion")
    expected = {n for n in after if before.get(n) != after[n]}
    if expected != changes.keys():
        raise ValueError("Incomplete delta")
    for name, sha in after.items():
        if not allowed(name) or current.get(name) not in (before.get(name), sha):
            raise ValueError(f"Unexpected path or conflicting change: {name}")
        if name in changes and digest(changes[name].encode()) != sha:
            raise ValueError(f"Corrupt payload: {name}")
    pending = [n for n in changes if current.get(n) != after[n]]
    for name in pending:
        print("replace" if name in before else "add", name)
    if not write:
        return
    for name in pending:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
            try:
                tmp.write(changes[name].encode())
            except Exception:
                tmp.close()
                temp.unlink()
                raise
        try:
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(name)
            if name in before:
                if digest(path.read_bytes()) != before[name]:
                    raise ValueError(f"Changed during deployment: {name}")
                temp.chmod(stat.S_IMODE(path.stat().st_mode))
                os.replace(temp, path)
            else:
                temp.chmod(0o644)
                if os.name == "nt":
                    os.rename(temp, path)  # Windows rename fails if the target exists.
                else:
                    os.link(temp, path)
        finally:
            if temp.exists():
                temp.unlink()
    if scan(root) != after:
        raise ValueError("Post-install verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scan", "pack", "check", "apply"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "scan":
        print(json.dumps(scan(root), sort_keys=True))
        return
    if not args.bundle:
        parser.error("--bundle required")
    if args.action == "pack":
        if not args.manifest:
            parser.error("--manifest required")
        def git(*params):
            return subprocess.check_output(["git", "-C", str(root), *params])
        revision = git("rev-parse", "HEAD").decode().strip()
        tracked = set(git("ls-files", "-z", "--", *PACKAGES).decode().split("\0"))
        bundle = delta(root, json.loads(args.manifest.read_text(encoding="utf-8-sig")), revision)
        if (git("status", "--porcelain", "--", *PACKAGES)
                or not bundle["after"].keys() <= tracked):
            parser.error("Commit and review package changes before packing")
        with args.bundle.open("x", encoding="utf-8") as out:
            json.dump(bundle, out, sort_keys=True)
        print(revision, hashlib.sha256(args.bundle.read_bytes()).hexdigest())
        return
    data = args.bundle.read_bytes()
    if not args.sha256 or hashlib.sha256(data).hexdigest() != args.sha256:
        parser.error("Supply the original --sha256 from pack")
    bundle = json.loads(data)
    print("Target", bundle["target"])
    install(root, bundle, args.action == "apply")


if __name__ == "__main__":
    main()
