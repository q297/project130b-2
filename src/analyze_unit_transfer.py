import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.alignment import dtw_mapping
from src.data.conversion_dataset import sentence_pairs
from src.data.unit_pairs import CACHE_DIR, warp_units
from src.data.units import assign_units, fit_kmeans
from src.models.unit_models import UnitHead

ROOT = Path(os.environ.get("PROJECT_ROOT", "/workspaces/project130-b2"))
RUN = ROOT / "outputs" / "gigaam_split2"
OUT = RUN / "analysis"
TRAIN = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18]
VAL, TEST = [3, 13], [19, 20]
SPEAKERS = TRAIN + VAL + TEST
UNIT_LAYER_POS = 1  # input_layers = [3, 6, 9, 12]; units are built on layer 6
SEED = 555


def split_of(speaker: int) -> str:
    return "test" if speaker in TEST else "val" if speaker in VAL else "train"


def load_speaker(speaker: int) -> list[dict]:
    """Cached pairs of one patient with the sentence id attached."""
    pairs = sentence_pairs(str(ROOT / "data" / "pair_dataset.ods"), [speaker])
    (cache,) = CACHE_DIR.glob(f"adapt_s{speaker}_*.pt")
    items = torch.load(cache, weights_only=True)
    assert len(items) == len(pairs)
    for item, pair in zip(items, pairs, strict=True):
        item["sentence"] = Path(pair["before"]).stem
        item["before"] = pair["before"]
    return items


def tolerant_acc(pred: torch.Tensor, target: torch.Tensor, tol: int) -> float:
    """A frame is correct if the predicted unit occurs in the target within +-tol frames."""
    hit = pred == target
    for shift in range(1, tol + 1):
        hit[shift:] |= pred[shift:] == target[:-shift]
        hit[:-shift] |= pred[:-shift] == target[shift:]
    return float(hit.float().mean())


def healthy_recordings(data: dict[int, list[dict]]) -> dict[int, dict[str, torch.Tensor]]:
    """speaker -> sentence -> layer-6 features of the recording before the operation."""
    out = {}
    for speaker, items in data.items():
        out[speaker] = {}
        for item in items:
            out[speaker].setdefault(item["sentence"], item["before_unit_feats"].float())
    return out


def cross_mappings(healthy: dict) -> dict:
    """(a, b, sentence) -> for every frame of patient a, the frame of patient b (DTW)."""
    jobs = [
        (a, b, s) for a in healthy for b in healthy if a != b for s in healthy[a] if s in healthy[b]
    ]
    return {
        (a, b, s): torch.from_numpy(dtw_mapping(healthy[a][s], healthy[b][s])[0]).float()
        for a, b, s in tqdm(jobs, desc="Cross-patient DTW")
    }


def speaker_means(healthy: dict) -> dict[int, torch.Tensor]:
    return {spk: torch.cat(list(rec.values())).mean(dim=0) for spk, rec in healthy.items()}


def cross_agreement(healthy: dict, mappings: dict, centroids, means=None) -> pd.DataFrame:
    """Per patient: agreement of their healthy units with other patients' units of the phrase."""

    def units_of(speaker: int, sentence: str) -> torch.Tensor:
        feats = healthy[speaker][sentence]
        return assign_units(feats - means[speaker] if means else feats, centroids)

    units = {spk: {s: units_of(spk, s) for s in rec} for spk, rec in healthy.items()}
    counts = torch.zeros(len(healthy), centroids.shape[0])
    for i, spk in enumerate(healthy):
        for u in units[spk].values():
            counts[i] += torch.bincount(u, minlength=centroids.shape[0])
    share = counts / counts.sum(dim=0).clamp(min=1)
    entropy = -(share * share.clamp(min=1e-12).log()).sum(dim=0)
    weight = counts.sum(dim=0) / counts.sum()
    eff_speakers = float((entropy.exp() * weight).sum())

    rows = []
    for a in healthy:
        single, vote, n = [], 0.0, 0
        for s, target in units[a].items():
            warped = [
                warp_units(units[b][s], mappings[a, b, s]) for b in healthy if (a, b, s) in mappings
            ]
            # voters: training patients only, as a model trained on them would have seen
            train_votes = [
                warp_units(units[b][s], mappings[a, b, s])
                for b in TRAIN
                if b != a and (a, b, s) in mappings
            ]
            single += [float((w == target).float().mean()) for w in warped]
            majority = torch.stack(train_votes).mode(dim=0).values
            vote += float((majority == target).sum())
            n += len(target)
        rows.append(
            {
                "speaker": a,
                "split": split_of(a),
                "cross_single": float(np.mean(single)),
                "cross_vote": vote / n,
                "eff_speakers_per_unit": eff_speakers,
            }
        )
    return pd.DataFrame(rows)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    head_ckpt = torch.load(
        RUN / "unit_head" / "best_unit_head_cer.pt", map_location="cpu", weights_only=False
    )
    dec_ckpt = torch.load(
        head_ckpt["data_cfg"]["unit_decoder_ckpt"], map_location="cpu", weights_only=False
    )
    centroids = dec_ckpt["centroids"]
    head = UnitHead(**head_ckpt["model_kwargs"]).to(device).eval()
    head.load_state_dict(head_ckpt["model"])

    data = {spk: load_speaker(spk) for spk in tqdm(SPEAKERS, desc="Load caches")}

    # --- 1. the head against the no-model copy baseline
    rows = []
    for speaker, items in data.items():
        for item in items:
            target = warp_units(assign_units(item["before_unit_feats"], centroids), item["mapping"])
            n = len(target)
            feats = item["feats"][:, :n]
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
                logits = head(feats[None].to(device))[0].float().cpu()
            pred = logits.argmax(dim=-1)
            top5 = logits.topk(5, dim=-1).indices
            copy = assign_units(feats[UNIT_LAYER_POS], centroids)
            rows.append(
                {
                    "speaker": speaker,
                    "split": split_of(speaker),
                    "sentence": item["sentence"],
                    "n_frames": n,
                    "head_top1": float((pred == target).float().mean()),
                    "head_top5": float((top5 == target[:, None]).any(dim=1).float().mean()),
                    "head_tol2": tolerant_acc(pred, target, 2),
                    "copy_top1": float((copy == target).float().mean()),
                    "copy_tol2": tolerant_acc(copy, target, 2),
                    "head_eq_copy": float((pred == copy).float().mean()),
                    "target_run_len": n / (1 + int((target[1:] != target[:-1]).sum())),
                }
            )
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "transfer_pairs.csv", index=False)
    cols = ["head_top1", "head_top5", "head_tol2", "copy_top1", "copy_tol2", "head_eq_copy"]
    per_speaker = pairs.groupby(["split", "speaker"])[[*cols, "target_run_len"]].mean()

    # --- 2. are the targets predictable from other patients' healthy speech
    healthy = healthy_recordings(data)
    mappings = cross_mappings(healthy)
    cross = cross_agreement(healthy, mappings, centroids)
    per_speaker = per_speaker.reset_index().merge(cross, on=["speaker", "split"])
    per_speaker.to_csv(OUT / "transfer_speakers.csv", index=False)
    print("\n=== Unit accuracy per patient (current 500 units) ===")
    print(per_speaker.round(3).to_string(index=False))
    print("\n=== By split ===")
    print(per_speaker.groupby("split")[[*cols, "cross_single", "cross_vote"]].mean().round(3))

    # --- 3. alternative vocabularies: fitted on the training patients' healthy sentences
    train_feats = torch.cat([f for spk in TRAIN for f in healthy[spk].values()])
    means = speaker_means(healthy)
    train_feats_norm = torch.cat([f - means[spk] for spk in TRAIN for f in healthy[spk].values()])
    rows = []
    for n_units in (50, 100, 200, 500):
        for norm in (False, True):
            cents = fit_kmeans(train_feats_norm if norm else train_feats, n_units, SEED)
            table = cross_agreement(healthy, mappings, cents, means if norm else None)
            by_split = table.groupby("split")[["cross_single", "cross_vote"]].mean()
            rows.append(
                {
                    "n_units": n_units,
                    "speaker_norm": norm,
                    "eff_speakers_per_unit": table["eff_speakers_per_unit"].iloc[0],
                    "vote_train": by_split.loc["train", "cross_vote"],
                    "vote_val": by_split.loc["val", "cross_vote"],
                    "vote_test": by_split.loc["test", "cross_vote"],
                    "single_all": table["cross_single"].mean(),
                }
            )
            print(rows[-1], flush=True)
    vocab = pd.DataFrame(rows)
    vocab.to_csv(OUT / "transfer_vocabularies.csv", index=False)
    print("\n=== Alternative vocabularies (k-means on training patients' healthy sentences) ===")
    print(vocab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
