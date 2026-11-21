#!/usr/bin/env python3
"""Remove known generated manuscript files; preserve sources and artifact data."""
import argparse
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DOCUMENTS = ('main', 'supplementary')
COMPILER_SUFFIXES = ('.aux', '.bbl', '.blg', '.fdb_latexmk', '.fls', '.log',
                     '.out', '.synctex.gz', '.toc')


def remove_generated(path, dry_run):
    if not path.exists() and not path.is_symlink():
        return
    print(('Would remove ' if dry_run else 'Removing ') + str(path.relative_to(PAPER)))
    if dry_run:
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true',
                        help='Remove complete build/ and dist/ directories for a rebuild.')
    parser.add_argument('--dry-run', action='store_true', help='List files without removing them.')
    args = parser.parse_args()
    if args.all:
        paths = [PAPER / name for name in ('build', 'dist')]
    else:
        build = PAPER / 'build'
        if build.is_symlink():
            raise SystemExit('Refusing to tidy a symlinked build/ directory.')
        paths = [build / (doc + suffix) for doc in DOCUMENTS for suffix in COMPILER_SUFFIXES]
    for path in paths:
        remove_generated(path, args.dry_run)


if __name__ == '__main__':
    main()
