"""Small CSV and summary helpers
These functions handle the exact dictionary/NumPy arrays emitted by the SD
experiments. Only reporting and plotting depend on them
"""
import csv
import math
from collections import defaultdict
from pathlib import Path


def _as_python(value):
    if hasattr(value, 'item') and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def column_rows(columns):
    """Make row dictionaries from a dict of same-length arrays and scalar labels"""
    if not columns:
        return []
    lengths = [len(x) for x in columns.values() if hasattr(x, '__len__') and not isinstance(x, (str, bytes, dict))]
    if lengths and any(n != lengths[0] for n in lengths):
        raise ValueError('Column arrays must all have the same length')
    n = lengths[0] if lengths else 1
    return [{key: _as_python(value[i]) if hasattr(value, '__len__') and not isinstance(value, (str, bytes, dict)) else _as_python(value)
             for key, value in columns.items()} for i in range(n)]


def write_csv(path, records):
    """Write list-of-dicts or column mapping, preserving first-seen column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(records, dict):
        records = column_rows(records)
    records = list(records)
    keys = list(dict.fromkeys(key for row in records for key in row))
    with path.open('w', newline='', encoding='utf-8') as fh:
        if not keys:
            return
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for row in records:
            writer.writerow({key: _as_python(value) for key, value in row.items()})


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def group_rows(rows, *fields):
    groups = {}
    for row in rows:
        key = tuple(row.get(f) for f in fields)
        groups.setdefault(key, []).append(row)
    return groups


def finite_mean(rows, field):
    values = []
    for row in rows:
        value = row.get(field)
        if value is None or value == '':
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values.append(number)
    return sum(values) / len(values) if values else float('nan')


def count_true(rows, field):
    return sum(str(row.get(field, '')).lower() in ('true', '1') for row in rows)


def true_value(value):
    return value is True or str(value).lower() in ('true', '1')


def print_table(rows):
    if not rows:
        return '(sem registros)'
    columns = list(dict.fromkeys(key for row in rows for key in row))
    def display(x):
        x = _as_python(x)
        if x is None: return ''
        if isinstance(x, float):
            return f'{x:.6g}' if math.isfinite(x) else str(x)
        return str(x)
    widths = {k: max(len(k), *(len(display(row.get(k))) for row in rows)) for k in columns}
    return '\n'.join(['  '.join(k.ljust(widths[k]) for k in columns)] +
                     ['  '.join(display(row.get(k)).ljust(widths[k]) for k in columns) for row in rows])
