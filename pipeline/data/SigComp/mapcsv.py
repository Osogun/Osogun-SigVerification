def test_mapping_consistency(orig_csv, mapped_csv, prefix):
    """Porównuje oryginalny i zmapowany plik CSV. Sprawdza, czy etykiety i pliki są zgodne po mapowaniu."""
    import pandas as pd
    orig = pd.read_csv(orig_csv, header=None, names=['p1', 'p2', 'label'])
    mapped = pd.read_csv(mapped_csv)
    assert len(orig) == len(mapped), f"Różna liczba wierszy: {len(orig)} vs {len(mapped)}"
    errors = []
    for i, (row_o, row_m) in enumerate(zip(orig.itertuples(index=False), mapped.itertuples(index=False))):
        # Sprawdź label
        if str(row_o.label) != str(row_m.label):
            errors.append(f"Wiersz {i}: label {row_o.label} != {row_m.label}")
        # Sprawdź ścieżki
        def expected_path(pseudo_path):
            s = str(pseudo_path).strip().replace("\\", "/")
            m = re.match(r"^(?P<id>[A-Za-z0-9]+)(_forg)?/?(?P<file>\d+_\d+\.(?:png|jpg))$", s, re.IGNORECASE)
            if not m:
                m = re.match(r"^(?P<id>[A-Za-z0-9]+)(_forg)?/(?P<file>\d+_\d+\.(?:png|jpg))$", s, re.IGNORECASE)
            if not m:
                return None
            kind = 'FORGED' if m.group(2) else 'GENUINE'
            file = m.group('file')
            return f"{prefix}/{kind}/{file}"
        exp1 = expected_path(row_o.p1)
        exp2 = expected_path(row_o.p2)
        if row_m.p1 != exp1:
            errors.append(f"Wiersz {i}: p1 {row_m.p1} != {exp1}")
        if row_m.p2 != exp2:
            errors.append(f"Wiersz {i}: p2 {row_m.p2} != {exp2}")
    if errors:
        print(f"\nBłędy spójności ({len(errors)}):")
        for e in errors[:10]:
            print(e)
        if len(errors) > 10:
            print(f"... (pokażę tylko 10 z {len(errors)})")
    else:
        print("Dane są spójne!")
# Skrypt do mapowania ścieżek z plików train_data.csv i test_data.csv
import pandas as pd
import re
from pathlib import Path

def map_path(pseudo_path):
    s = str(pseudo_path).strip().replace("\\", "/")
    # Rozpoznaj id i czy forged
    m = re.match(r"^(?P<id>[A-Za-z0-9]+)(_forg)?/?(?P<file>\d+_\d+\.(?:png|jpg))$", s, re.IGNORECASE)
    if not m:
        m = re.match(r"^(?P<id>[A-Za-z0-9]+)(_forg)?/(?P<file>\d+_\d+\.(?:png|jpg))$", s, re.IGNORECASE)
    if not m:
        return None, None, None, None
    id_ = m.group('id')
    kind = 'FORGED' if m.group(2) else 'GENUINE'
    file = m.group('file')
    return id_, kind, file

def process_file(input_csv, output_base):
    df = pd.read_csv(input_csv, header=None, names=['p1', 'p2', 'label'])
    mapped_rows = []
    for idx, row in df.iterrows():
        # Określ prefix train/test na podstawie pliku wejściowego
        if 'train' in input_csv.lower():
            prefix = 'train'
        elif 'test' in input_csv.lower():
            prefix = 'test'
        else:
            prefix = ''
        p1_id, p1_kind, p1_file = map_path(row['p1'])
        p2_id, p2_kind, p2_file = map_path(row['p2'])
        if None in (p1_id, p1_kind, p1_file, p2_id, p2_kind, p2_file):
            continue
        p1_full = f"{prefix}/{p1_kind}/{p1_file}"
        p2_full = f"{prefix}/{p2_kind}/{p2_file}"
        mapped_rows.append({
            'p1': p1_full,
            'p2': p2_full,
            'label': row['label']
        })
    mapped_df = pd.DataFrame(mapped_rows)
    mapped_csv = f"{output_base}_mapped.csv"
    mapped_df.to_csv(mapped_csv, index=False)
    print(f"Done: {output_base} -> {mapped_csv}")

if __name__ == "__main__":
    # Przetwarzaj oba pliki
    process_file('train_data.csv', 'train_data')
    process_file('test_data.csv', 'test_data')
    # Test spójności
    print("\nTest spójności train:")
    test_mapping_consistency('train_data.csv', 'train_data_mapped.csv', 'train')
    print("\nTest spójności test:")
    test_mapping_consistency('test_data.csv', 'test_data_mapped.csv', 'test')
import re
from pathlib import Path

BASE = "train"  # np. 'train' / 'test' albo None
FLAGS = re.IGNORECASE

re_genuine = re.compile(
    r'^(?P<id>[0-9A-Za-z]+)/(?P<file>\d+_\d+\.(?:png|jpg))$', re.IGNORECASE
)

re_forged = re.compile(
    r'^(?P<id>[0-9A-Za-z]+)_forg/(?P<file>\d+_\d+\.(?:png|jpg))$', re.IGNORECASE
)


def map_one(raw: str) -> tuple[str, str]:
    """Zwraca (mapped_path, id_autora)."""
    s = raw.strip().lstrip("/").replace("\\", "/")
    m = re_genuine.match(s)
    if m:
        out = Path("genuine") / m.group("file")
        return (str(Path(BASE)/out) if BASE else str(out), m.group("id"))
    m = re_forged.match(s)
    if m:
        out = Path("forged") / m.group("file")
        return (str(Path(BASE)/out) if BASE else str(out), m.group("id"))
    raise ValueError(f"Nie rozpoznaję ścieżki: {raw}")

# --- przykłady sanity-check ---
print(map_one("033/02_033.png"))                 # -> ('genuine/02_033.png', '033')
print(map_one("033_forg/03_0203033.PNG"))        # -> ('forged/03_0203033.PNG', '033')
print(map_one("USERX/12_12345.jpg"))             # -> ('genuine/12_12345.jpg', 'USERX')
print(map_one("USERX_forg/01_009912345.JPG"))    # -> ('forged/01_009912345.JPG', 'USERX')
