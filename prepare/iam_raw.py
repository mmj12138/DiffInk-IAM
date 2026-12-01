"""Run the upstream Character Queries converter and attach IAM writer metadata."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ANNOTATION_SPLITS = {
    'trainset_segmented': 'train',
    'testset_v_segmented': 'validation',
    'testset_t_segmented': 'test',
    'testset_f_segmented': 'test',
}
UPSTREAM_CONVERTER = Path(__file__).resolve().parent / 'third_party/character-queries/convert_gt.py'
LINE_KEY = re.compile(r'([a-z]\d{2}-\d+[a-z]?)-\d+\.xml', re.IGNORECASE)


def load_writers(path):
    writers = {}
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            continue
        if len(fields) < 2 or not fields[1].isdigit():
            raise ValueError(f'{path}:{number}: expected a form ID and numeric writer ID')
        form, writer = fields[:2]
        if writers.setdefault(form, writer) != writer:
            raise ValueError(f'{path}:{number}: conflicting writer IDs for {form}')
    return writers


def convert_archive(archive, annotations, forms, output):
    """Write one enriched JSON per annotated IAM line and return the count."""
    writers = load_writers(forms)
    annotation_files = [annotations / f'{stem}.json' for stem in ANNOTATION_SPLITS]
    records = {}
    for path in annotation_files:
        entries = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f'{path}: expected a nonempty mapping of line keys to annotations')
        for key in entries:
            match = LINE_KEY.fullmatch(key)
            if match is None or key in records:
                raise ValueError(f'{path}: invalid or duplicate line key {key!r}')
            form = match[1]
            if form not in writers:
                raise ValueError(f'{path}: missing IAM writer mapping for {key} (form {form})')
            records[key] = (path.stem, form)

    subprocess.run(
        [sys.executable, '-E', str(UPSTREAM_CONVERTER), '-t', 'iam',
         '-d', str(archive), '-s', *map(str, annotation_files), '-o', str(output)],
        check=True,
    )

    for key, (stem, form) in records.items():
        path = output / stem / f'{key}.json'
        if not path.is_file():
            raise ValueError(f'{archive}: Character Queries did not produce a JSON for {key}')
        record = json.loads(path.read_text(encoding='utf-8'))
        record.update(form_id=form, writer_id=writers[form],
                      split=ANNOTATION_SPLITS[stem], mapping_status='mapped')
        with path.open('w', encoding='utf-8') as dest:
            json.dump(record, dest, ensure_ascii=False, indent=2)
    return len(records)


def add_raw_arguments(parser, *, required=False):
    parser.add_argument('--archive', type=Path, required=required, help='IAM-OnDB lineStrokes-all.tar.gz')
    parser.add_argument('--annotations', type=Path, required=required, help='Directory with four Character Queries JSONs')
    parser.add_argument('--forms', type=Path, required=required, help='IAM-OnDB forms.txt writer metadata')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_raw_arguments(parser, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory for enriched JSONs')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Choose a new output directory: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='diffink-iam-', dir=args.output.parent) as staging:
        converted = Path(staging) / 'lines'
        count = convert_archive(args.archive, args.annotations, args.forms, converted)
        converted.rename(args.output)
    print(f'Converted {count} annotated IAM lines into {args.output}', flush=True)


if __name__ == '__main__':
    main()
