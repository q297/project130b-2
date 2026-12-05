from pathlib import Path

import pandas as pd


def _load_pairs(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".ods":
        df = pd.read_excel(path, engine="odf")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported pairs file format: {suffix}")

    required = {"before", "after", "speaker"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Pairs file missing columns: {missing}")
    return df.dropna().reset_index(drop=True)


def load_sentence_texts(path: str) -> dict[str, str]:
    """GOST sentence texts: sentence id (wav file stem, e.g. "10") -> text"""
    df = pd.read_excel(path, engine="odf") if path.endswith(".ods") else pd.read_csv(path)
    return {str(int(r.sentence)): str(r.text).strip() for r in df.itertuples()}


def sentence_text(texts: dict[str, str], path: str) -> str:
    sentence = Path(path).stem
    if sentence not in texts:
        raise KeyError(f"No reference text for sentence {sentence!r} ({path})")
    return texts[sentence]
