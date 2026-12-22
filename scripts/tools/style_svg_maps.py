"""Style working maps and produce separate copies of byte-pinned inputs."""

import argparse
import hashlib
from pathlib import Path

from robot_sf.render.svg_style import style_svg


def map_outputs(root: Path) -> dict[Path, Path]:
    """Return each source and its display file, checking frozen inputs before writing."""
    copies = root / "styled"
    sources = {}
    for line in (copies / "sources.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        source = root / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen map changed: {source}")
        sources[source] = copies / name
    for path in sorted(root.rglob("*.svg")):
        if not path.is_relative_to(copies):
            sources.setdefault(path, path)
    orphaned = set(copies.rglob("*.svg")) - set(sources.values())
    if orphaned:
        raise ValueError(f"Styled maps without a frozen source: {sorted(orphaned)}")
    return sources


def main() -> int:
    """Return a nonzero status in check mode if any map needs styling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any map needs styling")
    args = parser.parse_args()
    changed = 0
    for source, output in map_outputs(Path("maps")).items():
        styled = style_svg(source.read_bytes())
        if output.exists():
            current = output.read_bytes()
            if current == styled:
                continue
            if source != output and style_svg(current) != styled:
                raise ValueError(f"Refusing to overwrite other edits in {output}")
        print(output)
        changed += 1
        if not args.check:
            output.parent.mkdir(exist_ok=True, parents=True)
            output.write_bytes(styled)
    print(f"{changed} maps {'need styling' if args.check else 'updated'}")
    return int(args.check and changed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
