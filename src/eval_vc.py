import gc
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import hydra
import mlflow
import pandas as pd
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf
from torchcodec.encoders import AudioEncoder
from tqdm import tqdm

from src.data.alignment import WavLMFeaturizer, dtw_mapping, warp_mel
from src.data.conversion_dataset import HeadConverter, mel_to_wav
from src.data.paired_dataset import _load_pairs, load_sentence_texts, sentence_text
from src.data.unit_pairs import UnitConverter, warp_units
from src.data.units import UnitResynthesizer, assign_units, speaker_vectors
from src.eval.metrics import GigaAMASR, SpeakerEmbedder, cer, mcd_dtw, speaker_similarity
from src.models.knnvc import KNNVC, load_audio
from src.models.knnvc.knnvc import SAMPLE_RATE, normalize_rms
from src.utils import compute_logmel
from src.visualizations.viz_utils import _logmel_to_waveform

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")

ALL_MODES = (
    "pre_real",
    "post_real",
    "pre_griffinlim",
    "pre_hifigan_resynth",
    "post_knnvc",
    "pre_warped_griffinlim",
    "post_head",
    "pre_units_resynth",
    "pre_warped_units",
    "post_units",
)
# checkpoint field each mode needs (beyond the always-set kNN-VC ones)
MODE_CKPT = {
    "post_head": "head_ckpt",
    "pre_units_resynth": "unit_decoder_ckpt",
    "pre_warped_units": "unit_decoder_ckpt",
    "post_units": "unit_head_ckpt",
}


@dataclass
class Config:
    """Schema only: values live in conf/eval_vc.yaml."""

    pairs_file: str = MISSING
    sentence_texts_file: str = MISSING
    data_root: str = MISSING
    test_speakers: list[int] = MISSING
    limit: int | None = MISSING

    modes: list[str] = MISSING

    wavlm_ckpt: str = MISSING
    hifigan_ckpt: str = MISSING
    topk: int = MISSING
    matching_scope: str = MISSING

    asr_model: str = MISSING
    sv_model: str = MISSING
    reference_text: str = MISSING
    compute_mcd: bool = MISSING

    griffinlim_n_mels: int = MISSING

    head_ckpt: str | None = MISSING
    unit_decoder_ckpt: str | None = MISSING
    unit_head_ckpt: str | None = MISSING
    featurizer_model: str = MISSING
    align_layer: int = MISSING
    griffin_lim_iters: int = MISSING
    run_name: str | None = MISSING

    out_dir: str = MISSING
    n_audio_artifacts: int = MISSING


cs = ConfigStore.instance()
cs.store(name="eval_vc_base_config", node=Config)


def _sentence_id(path: str) -> str:
    return Path(path).stem


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_wav(wav: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    AudioEncoder(wav[None].cpu(), sample_rate=SAMPLE_RATE).to_file(str(path))


def _build_items(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _load_pairs(cfg.pairs_file)
    df["speaker"] = df["speaker"].astype(int)
    df["sentence"] = df["before"].map(_sentence_id)

    test = df[df["speaker"].isin(set(cfg.test_speakers))]
    if cfg.limit is not None:
        test = test.groupby("speaker", group_keys=False).head(cfg.limit)
    test = test.reset_index(drop=True)
    test["item"] = [
        f"spk{r.speaker}_s{r.sentence}_{Path(r.after).parent.name}" for r in test.itertuples()
    ]
    return df, test


def _matching_pool(knnvc: KNNVC, cfg: Config, df: pd.DataFrame):
    """Features of all recordings prior to the operation + speaker/phrase ID for each frame"""
    befores = df.drop_duplicates("before")
    if cfg.matching_scope == "speaker":
        befores = befores[befores["speaker"].isin(set(cfg.test_speakers))]
    elif cfg.matching_scope != "all":
        raise ValueError(f"Unknown matching_scope: {cfg.matching_scope!r}")

    feats, spk, sent = [], [], []
    for r in tqdm(list(befores.itertuples()), desc="Matching pool", leave=False):
        f = knnvc.get_features(Path(cfg.data_root) / r.before, trim=True)
        feats.append(f)
        spk += [r.speaker] * len(f)
        sent += [r.sentence] * len(f)
    return torch.cat(feats), pd.Series(spk).to_numpy(), pd.Series(sent).to_numpy()


def _test_speaker_vectors(cfg: Config, df: pd.DataFrame, test: pd.DataFrame, sv_model: str, device):
    """Speaker vector for each test pair: average x-vector of recordings before the operation of this
    speaker, except for the recording of the same phrase (as in decoder training)"""
    root = Path(cfg.data_root)
    sv = SpeakerEmbedder(sv_model, device)
    befores = df[df["speaker"].isin(set(cfg.test_speakers))].drop_duplicates("before")
    refs = [
        {
            "speaker": r.speaker,
            "sentence": r.sentence,
            "xvec": sv.embed(normalize_rms(load_audio(root / r.before))),
        }
        for r in tqdm(list(befores.itertuples()), desc="Speaker x-vectors", leave=False)
    ]
    del sv
    _free_gpu()
    items = [{"speaker": r.speaker, "sentence": r.sentence} for r in test.itertuples()]
    return dict(zip(test["item"], speaker_vectors(items, refs), strict=True))


class _Models:
    """Models and pools for generation. Each one is loaded on first use, so only the
    modes that still have missing files load anything."""

    def __init__(self, cfg: Config, df: pd.DataFrame, test: pd.DataFrame, device):
        self.cfg, self.df, self.test, self.device = cfg, df, test, device
        self.pool_minutes: dict[str, float] = {}
        self._spk_vectors: dict[str, dict[str, torch.Tensor]] = {}

    @cached_property
    def knnvc(self) -> KNNVC:
        cache_dir = Path(__file__).parent / "data" / "assets" / "wavlm_l6"
        return KNNVC(self.cfg.wavlm_ckpt, self.cfg.hifigan_ckpt, self.device, cache_dir=cache_dir)

    @cached_property
    def pool(self):
        feats, spk, sent = _matching_pool(self.knnvc, self.cfg, self.df)
        return feats.to(self.device), spk, sent

    @cached_property
    def featurizer(self) -> WavLMFeaturizer:
        return WavLMFeaturizer(self.cfg.featurizer_model, self.device, [self.cfg.align_layer])

    @cached_property
    def head(self) -> HeadConverter:
        return HeadConverter(self.cfg.head_ckpt, self.device, self.cfg.griffin_lim_iters)

    @cached_property
    def units(self) -> UnitResynthesizer:
        return UnitResynthesizer(
            self.cfg.unit_decoder_ckpt, self.device, self.cfg.griffin_lim_iters
        )

    @cached_property
    def unit_converter(self) -> UnitConverter:
        return UnitConverter(self.cfg.unit_head_ckpt, self.device, self.cfg.griffin_lim_iters)

    def spk_vectors(self, sv_model: str) -> dict[str, torch.Tensor]:
        if sv_model not in self._spk_vectors:
            self._spk_vectors[sv_model] = _test_speaker_vectors(
                self.cfg, self.df, self.test, sv_model, self.device
            )
        return self._spk_vectors[sv_model]


def _load_pair(r) -> tuple[torch.Tensor, torch.Tensor]:
    return normalize_rms(load_audio(r.before_path)), normalize_rms(load_audio(r.after_path))


def _dtw_to_before(featurizer, wav_before: torch.Tensor, wav_after: torch.Tensor):
    """Frame mapping after -> before from DTW on WavLM features, and the "before" features"""
    feats_before = featurizer(wav_before)[0]
    mapping, _ = dtw_mapping(featurizer(wav_after)[0], feats_before)
    return mapping, feats_before


def _pre_real(m: _Models, r):
    return normalize_rms(load_audio(r.before_path))


def _post_real(m: _Models, r):
    return normalize_rms(load_audio(r.after_path))


def _pre_griffinlim(m: _Models, r):
    n_mels = m.cfg.griffinlim_n_mels
    logmel = compute_logmel(load_audio(r.before_path)[None].to(m.device), n_mels)
    return normalize_rms(_logmel_to_waveform(logmel.cpu(), n_mels=n_mels)[0])


def _pre_hifigan_resynth(m: _Models, r):
    return m.knnvc.vocode(m.knnvc.get_features(r.before_path))


def _post_knnvc(m: _Models, r):
    feats, spk, sent = m.pool
    # leave-one-out: exclude frames of the same phrase from the matching set
    keep = sent != r.sentence
    if m.cfg.matching_scope == "speaker":
        keep &= spk == r.speaker
    matching_set = feats[torch.from_numpy(keep).to(m.device)]
    m.pool_minutes[r.item] = matching_set.shape[0] * 0.02 / 60
    return m.knnvc.convert(r.after_path, matching_set, topk=m.cfg.topk)


def _pre_warped_griffinlim(m: _Models, r):
    n_mels = m.cfg.griffinlim_n_mels
    wav_before, wav_after = _load_pair(r)
    before_mel = compute_logmel(wav_before[None].to(m.device), n_mels)[0].cpu()
    n_after = compute_logmel(wav_after[None].to(m.device), n_mels).shape[-1]
    mapping, _ = _dtw_to_before(m.featurizer, wav_before, wav_after)
    warped = warp_mel(before_mel, mapping, n_after)
    return mel_to_wav(warped, n_mels, m.cfg.griffin_lim_iters)


def _post_head(m: _Models, r):
    return m.head.convert(load_audio(r.after_path))


def _pre_units_resynth(m: _Models, r):
    spk = m.spk_vectors(m.units.cfg["sv_model"])[r.item]
    return m.units.resynth(load_audio(r.before_path), spk)


def _pre_warped_units(m: _Models, r):
    units = m.units
    wav_before, wav_after = _load_pair(r)
    mapping, feats_before = _dtw_to_before(units.featurizer, wav_before, wav_after)
    target = warp_units(assign_units(feats_before, units.centroids), torch.from_numpy(mapping))
    spk = m.spk_vectors(units.cfg["sv_model"])[r.item]
    mel = units.decode_mel(target, spk, wav_after.shape[-1] // 160)
    return mel_to_wav(mel, units.cfg["n_mels"], m.cfg.griffin_lim_iters)


def _post_units(m: _Models, r):
    converter = m.unit_converter
    spk = m.spk_vectors(converter.resynth.cfg["sv_model"])[r.item]
    return converter.convert(load_audio(r.after_path), spk)


GENERATORS = {
    "pre_real": _pre_real,
    "post_real": _post_real,
    "pre_griffinlim": _pre_griffinlim,
    "pre_hifigan_resynth": _pre_hifigan_resynth,
    "post_knnvc": _post_knnvc,
    "pre_warped_griffinlim": _pre_warped_griffinlim,
    "post_head": _post_head,
    "pre_units_resynth": _pre_units_resynth,
    "pre_warped_units": _pre_warped_units,
    "post_units": _post_units,
}
assert set(GENERATORS) == set(ALL_MODES)


def generate(cfg: Config, df: pd.DataFrame, test: pd.DataFrame, out_dir: Path, device):
    """Writes <out_dir>/<mode>/<item>.wav for every mode; existing files are kept."""
    root = Path(cfg.data_root)
    rows = test.assign(
        before_path=[root / p for p in test["before"]],
        after_path=[root / p for p in test["after"]],
    )
    models = _Models(cfg, df, test, device)
    for r in tqdm(list(rows.itertuples()), desc="Generate"):
        for mode in cfg.modes:
            path = out_dir / mode / f"{r.item}.wav"
            if not path.exists():
                _save_wav(GENERATORS[mode](models, r), path)

    pool_minutes = models.pool_minutes
    del models
    _free_gpu()
    return pool_minutes


def _reference_texts(cfg: Config, test: pd.DataFrame, asr: GigaAMASR, out_dir) -> dict[str, str]:
    """Reference text for each test item"""
    if cfg.reference_text == "gold":
        texts = load_sentence_texts(cfg.sentence_texts_file)
        return {r.item: sentence_text(texts, r.before) for r in test.itertuples()}
    if cfg.reference_text != "pre_asr":
        raise ValueError(f"Unknown reference_text: {cfg.reference_text!r}")

    cache_file = out_dir / f"transcripts_{cfg.asr_model.replace('/', '_')}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [p for p in test["before"].drop_duplicates() if p not in cache]
    if todo:
        wavs = [load_audio(Path(cfg.data_root) / p) for p in tqdm(todo, desc="Load refs")]
        for p, t in zip(todo, asr.transcribe(wavs), strict=True):
            cache[p] = t
        cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return {r.item: cache[r.before] for r in test.itertuples()}


def evaluate(cfg: Config, df: pd.DataFrame, test: pd.DataFrame, out_dir: Path, device):
    rows = [
        {"item": r.item, "speaker": r.speaker, "sentence": r.sentence} for r in test.itertuples()
    ]

    # CER
    asr = GigaAMASR(cfg.asr_model, device)
    refs = _reference_texts(cfg, test, asr, out_dir)
    for mode in cfg.modes:
        wavs = [load_audio(out_dir / mode / f"{r['item']}.wav") for r in rows]
        for row, hyp in zip(rows, asr.transcribe(wavs), strict=True):
            row[f"{mode}/text"] = hyp
            row[f"{mode}/cer"] = cer(refs[row["item"]], hyp)
    for row in rows:
        row["reference"] = refs[row["item"]]
    del asr
    _free_gpu()

    # Speaker similarity
    sv = SpeakerEmbedder(cfg.sv_model, device)
    root = Path(cfg.data_root)
    spk_befores = df[df["speaker"].isin(set(cfg.test_speakers))].drop_duplicates("before")
    ref_embs = {r.before: sv.embed(load_audio(root / r.before)) for r in spk_befores.itertuples()}
    for row in tqdm(rows, desc="Speaker sim"):
        refs_spk = spk_befores[
            (spk_befores["speaker"] == row["speaker"])
            & (spk_befores["sentence"] != row["sentence"])
        ]["before"]
        centroid_set = torch.stack([ref_embs[b] for b in refs_spk])
        for mode in cfg.modes:
            emb = sv.embed(load_audio(out_dir / mode / f"{row['item']}.wav"))
            row[f"{mode}/sim"] = speaker_similarity(emb, centroid_set)
    del sv
    _free_gpu()

    if cfg.compute_mcd:
        for row in tqdm(rows, desc="MCD"):
            reference = load_audio(out_dir / "pre_real" / f"{row['item']}.wav")
            for mode in cfg.modes:
                if mode == "pre_real":
                    continue
                row[f"{mode}/mcd"] = mcd_dtw(
                    load_audio(out_dir / mode / f"{row['item']}.wav"), reference
                )

    return pd.DataFrame(rows)


@hydra.main(version_base="1.3", config_path="../conf", config_name="eval_vc")
def main(cfg: Config) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    unknown = set(cfg.modes) - set(ALL_MODES)
    if unknown:
        raise ValueError(f"Unknown modes: {unknown}")
    for mode in cfg.modes:
        if mode in MODE_CKPT and getattr(cfg, MODE_CKPT[mode]) is None:
            raise ValueError(f"{mode} requires {MODE_CKPT[mode]}")
    if cfg.compute_mcd and "pre_real" not in cfg.modes:
        raise ValueError("compute_mcd requires 'pre_real' in modes")

    run_name = cfg.run_name or f"knnvc_{cfg.matching_scope}_k{cfg.topk}"
    out_dir = Path(cfg.out_dir) / run_name
    df, test = _build_items(cfg)
    print(f"Test pairs: {len(test)}")

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))
        pool_minutes = generate(cfg, df, test, out_dir, device)
        if device.type == "cuda":
            mlflow.log_metric("gen_max_memory_gb", torch.cuda.max_memory_allocated() / 2**30)

        results = evaluate(cfg, df, test, out_dir, device)
        results.to_csv(out_dir / "results.csv", index=False)
        mlflow.log_artifact(str(out_dir / "results.csv"))

        summary = {}
        for mode in cfg.modes:
            summary[f"{mode}/cer_median"] = float(results[f"{mode}/cer"].median())
            summary[f"{mode}/cer_mean"] = float(results[f"{mode}/cer"].clip(upper=1).mean())
            for metric in ("sim", "mcd"):
                col = f"{mode}/{metric}"
                if col in results:
                    summary[col] = float(results[col].mean())
        if pool_minutes:
            summary["matching_set_minutes"] = sum(pool_minutes.values()) / len(pool_minutes)
        mlflow.log_metrics({k.replace("/", "_"): v for k, v in summary.items()})

        for item in results["item"].head(cfg.n_audio_artifacts):
            for mode in cfg.modes:
                mlflow.log_artifact(
                    str(out_dir / mode / f"{item}.wav"), artifact_path=f"audio/{item}"
                )

        print("\n=== Summary ===")
        for mode in cfg.modes:
            parts = [
                f"{m.upper()}={summary[f'{mode}/{m}']:.3f}"
                for m in ("cer_median", "cer_mean", "sim", "mcd")
                if f"{mode}/{m}" in summary
            ]
            print(f"{mode:<22} " + "  ".join(parts))
        for k, v in summary.items():
            if "/" not in k:
                print(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
