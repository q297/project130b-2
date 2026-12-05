import functools
import os
import random
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import src.train_unit_head as tuh
from src.adapt_unit_head import subset
from src.data.conversion_dataset import phoneme_pairs, sentence_pairs
from src.data.unit_pairs import UnitPairDataset, collate_unit_pairs
from src.data.units import assign_units
from src.eval.metrics import cer
from src.models.unit_models import UnitHead
from src.train_unit_head import run_epoch
from src.train_utils import seed_everything

ROOT = Path(os.environ.get("PROJECT_ROOT", "/workspaces/project130-b2"))
RUN = ROOT / "outputs" / "gigaam_split2"
OUT = RUN / "analysis"
PAIRS = str(ROOT / "data" / "pair_dataset.ods")
TRAIN = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18]
UNSEEN = {"val": [3, 13], "test": [19, 20]}
PHONEME_VAL = ["Gr1-2/13", "Gr1-2/14", "Gr2-2/14", "Gr2-2/15"]
EPOCHS, REPORT_EPOCH = 12, 6  # the baseline's validation accuracy peaks around epoch 6
SEED = 555
# conf/train_unit_head.yaml
CFG = SimpleNamespace(
    segment_frames=150, augmentations=True, label_smoothing=0.1, lr=3e-4, weight_decay=1e-2
)
MODEL = {"d_model": 256, "n_conv": 3, "n_transformer": 4, "n_heads": 4, "dropout": 0.1}
PROBE_CFG = SimpleNamespace(
    data_root=str(ROOT),
    sentence_texts_file=str(ROOT / "data" / "sentence-text.ods"),
    asr_model="v3_rnnt",
    sv_model="microsoft/wavlm-base-plus-sv",
    griffin_lim_iters=64,
)
# one ASR / speaker model for all patients instead of one per UnitCerProbe
tuh.GigaAMASR = functools.cache(tuh.GigaAMASR)
tuh.SpeakerEmbedder = functools.cache(tuh.SpeakerEmbedder)


def accuracy(model, ds: UnitPairDataset, idx: list[int], device) -> float:
    if not idx:
        return float("nan")
    loader = DataLoader(subset(ds, idx, False, CFG), batch_size=16, collate_fn=collate_unit_pairs)
    return run_epoch(model, loader, device, CFG)["acc"]


def copy_accuracy(ds: UnitPairDataset, idx: list[int], centroids) -> float:
    correct = total = 0
    for i in idx:
        target = ds.targets[i]
        copy = assign_units(ds.items[i]["feats"][1, : len(target)], centroids)  # layer 6
        correct += int((copy == target).sum())
        total += len(target)
    return correct / max(total, 1)


def train_head(ds: UnitPairDataset, idx: list[int], n_units: int, device, evaluate):
    """Returns the evaluation history and the model as it was after REPORT_EPOCH."""
    seed_everything(SEED)
    model = UnitHead(n_input_layers=4, n_units=n_units, **MODEL).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    loader = DataLoader(
        subset(ds, idx, True, CFG),
        batch_size=16,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_unit_pairs,
        num_workers=2,
    )
    history, snapshot = [], None
    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, loader, device, CFG, optimizer)
        if epoch == REPORT_EPOCH:
            snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 2 == 0:
            history.append({"epoch": epoch, **evaluate(model)})
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in history[-1].items()})
    model.load_state_dict(snapshot)
    return history, model.eval()


def patient_cer(speaker: int, model, decoder, dec_ckpt, common: dict, device) -> pd.DataFrame:
    """CER of one patient's pairs: units predicted by `model` and units copied from the input."""
    ds = UnitPairDataset(sentence_pairs(PAIRS, [speaker]), split_name=f"adapt_s{speaker}", **common)
    probe = tuh.UnitCerProbe(PROBE_CFG, ds, decoder, dec_ckpt["data_cfg"]["n_mels"], device)
    centroids = dec_ckpt["centroids"]
    out = {
        "speaker": speaker,
        "sentence": [Path(p["before"]).stem for p in ds.pairs],
        "after": [p["after"] for p in ds.pairs],
    }
    units = {
        "unseen_head": [probe.predict_units(model, i) for i in range(len(ds))],
        "copy": [assign_units(it["feats"][1], centroids) for it in ds.items],
    }
    for name, seqs in units.items():
        wavs = [probe.to_wav(probe.decode(u, i)) for i, u in enumerate(seqs)]
        hyps = probe.asr.transcribe(wavs)
        out[f"cer_{name}"] = [min(cer(r, h), 1.0) for r, h in zip(probe.refs, hyps, strict=True)]
    return pd.DataFrame(out)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head_ckpt = torch.load(
        RUN / "unit_head" / "best_unit_head_cer.pt", map_location="cpu", weights_only=False
    )
    dec_ckpt = torch.load(
        head_ckpt["data_cfg"]["unit_decoder_ckpt"], map_location="cpu", weights_only=False
    )
    centroids = dec_ckpt["centroids"]
    common = {
        "data_root": ROOT,
        "featurizer_model": head_ckpt["data_cfg"]["featurizer_model"],
        "input_layers": head_ckpt["data_cfg"]["input_layers"],
        "align_layer": head_ckpt["data_cfg"]["align_layer"],
        "unit_layer": dec_ckpt["data_cfg"]["unit_layer"],
        "centroids": centroids,
        "device": device,
    }
    # same pair list as train_unit_head, so its feature cache is reused
    train_pairs = sentence_pairs(PAIRS, TRAIN) + phoneme_pairs(
        ROOT, exclude=PHONEME_VAL, post_stages=[2, 3, 4]
    )
    train_ds = UnitPairDataset(train_pairs, split_name="train", **common)
    unseen_ds = {
        spk: UnitPairDataset(sentence_pairs(PAIRS, [spk]), split_name=f"adapt_s{spk}", **common)
        for group in UNSEEN.values()
        for spk in group
    }

    def sentence_of(pair: dict) -> str:
        return Path(pair["before"]).stem

    sent_idx = [i for i, p in enumerate(train_pairs) if p["kind"] == "sentence"]
    phon_idx = [i for i, p in enumerate(train_pairs) if p["kind"] == "phoneme"]
    phrases = sorted({sentence_of(train_pairs[i]) for i in sent_idx}, key=int)
    held_phrases = set(random.Random(SEED).sample(phrases, 5))
    print("Held-out phrases:", sorted(held_phrases, key=int))

    # --- 1. phrases
    seen_phrase = [i for i in sent_idx if sentence_of(train_pairs[i]) not in held_phrases]
    new_phrase = [i for i in sent_idx if sentence_of(train_pairs[i]) in held_phrases]

    def unseen_split(spk: int, held: bool) -> list[int]:
        pairs = unseen_ds[spk].pairs
        return [i for i, p in enumerate(pairs) if (sentence_of(p) in held_phrases) == held]

    def cells(score) -> dict:
        out = {
            "seen_patient/seen_phrase": score(train_ds, seen_phrase),
            "seen_patient/new_phrase": score(train_ds, new_phrase),
        }
        for group, speakers in UNSEEN.items():
            for held, name in ((False, "seen_phrase"), (True, "new_phrase")):
                values = [score(unseen_ds[s], unseen_split(s, held)) for s in speakers]
                out[f"{group}_patient/{name}"] = float(np.mean(values))
        return out

    print("\n=== 1. Five phrases removed from training ===")
    history, _ = train_head(
        train_ds,
        seen_phrase + phon_idx,
        centroids.shape[0],
        device,
        lambda model: cells(lambda ds, idx: accuracy(model, ds, idx, device)),
    )
    table = pd.DataFrame(history)
    table.loc[len(table)] = {
        "epoch": "copy",
        **cells(lambda ds, i: copy_accuracy(ds, i, centroids)),
    }
    table.to_csv(OUT / "generalization_phrases.csv", index=False)
    print(table.round(3).T.to_string(header=False))

    # --- 2. patients
    print("\n=== 2. Training patients held out, 4 folds ===")
    order = TRAIN.copy()
    random.Random(SEED).shuffle(order)
    decoder, _ = tuh.load_decoder(head_ckpt["data_cfg"]["unit_decoder_ckpt"], device)
    rows, fold_models = [], []
    for fold in range(4):
        held = set(order[fold::4])
        speaker_of = {i: int(train_pairs[i]["speaker"][1:]) for i in sent_idx}
        keep = [i for i in sent_idx if speaker_of[i] not in held] + phon_idx
        by_speaker = {s: [i for i in sent_idx if speaker_of[i] == s] for s in held}
        print("fold", fold, "held out:", sorted(held))
        history, model = train_head(
            train_ds,
            keep,
            centroids.shape[0],
            device,
            lambda model, sp=by_speaker: {
                f"s{s}": accuracy(model, train_ds, idx, device) for s, idx in sp.items()
            },
        )
        at = next(h for h in history if h["epoch"] == REPORT_EPOCH)
        fold_models.append((sorted(held), {k: v.cpu() for k, v in model.state_dict().items()}))
        for s, idx in by_speaker.items():
            rows.append(
                {
                    "speaker": s,
                    "fold": fold,
                    "acc_unseen": at[f"s{s}"],
                    "acc_unseen_best": max(h[f"s{s}"] for h in history),
                    "copy": copy_accuracy(train_ds, idx, centroids),
                }
            )
    folds = pd.DataFrame(rows).sort_values("speaker")
    seen = pd.read_csv(OUT / "transfer_speakers.csv").set_index("speaker")
    folds["acc_when_trained_on"] = folds["speaker"].map(seen["head_top1"])
    folds["cross_vote"] = folds["speaker"].map(seen["cross_vote"])
    folds.to_csv(OUT / "generalization_patients.csv", index=False)
    print(folds.round(3).to_string(index=False))
    print(folds.drop(columns=["speaker", "fold"]).mean().round(3).to_string())

    # --- 3. CER when the patient is unseen: 16 training patients (fold models) + val and test
    print("\n=== 3. CER on patients the head has not seen ===")
    model = UnitHead(**head_ckpt["model_kwargs"]).to(device).eval()
    cer_rows = []
    try:
        for held, state in fold_models:
            model.load_state_dict(state)
            cer_rows += [patient_cer(s, model, decoder, dec_ckpt, common, device) for s in held]
        model.load_state_dict(head_ckpt["model"])
        for group in UNSEEN.values():
            cer_rows += [patient_cer(s, model, decoder, dec_ckpt, common, device) for s in group]
    except URLError as err:
        # the GigaAM weights are downloaded on first use
        print(f"CER skipped, the ASR weights are not available: {err}")
        return
    cers = pd.concat(cer_rows)
    items = pd.read_csv(OUT / "items.csv")
    items["sentence"] = items["sentence"].astype(str)
    for col in ("cer_post_real", "cer_ceiling", "cer_head"):
        items[col] = items[col].clip(upper=1)
    keys = ["speaker", "sentence", "after"]
    cers = cers.merge(items[[*keys, "split", "cer_post_real", "cer_ceiling", "cer_head"]], on=keys)
    cers = cers.rename(columns={"cer_head": "cer_trained_on_head"})
    cers.to_csv(OUT / "generalization_cer.csv", index=False)
    cols = ["cer_post_real", "cer_copy", "cer_unseen_head", "cer_trained_on_head", "cer_ceiling"]
    per_speaker = cers.groupby(["split", "speaker"])[cols].mean()
    print(per_speaker.round(3).to_string())
    print(per_speaker.groupby("split").mean().round(3).to_string())
    train = per_speaker.loc["train"]
    better = int((train["cer_unseen_head"] < train["cer_post_real"]).sum())
    print(f"training patients where the unseen head beats post_real: {better} of {len(train)}")
    pairs = cers[cers["split"] == "train"]
    diff = pairs["cer_unseen_head"] - pairs["cer_post_real"]
    print(
        f"pairs of training patients: better {int((diff < 0).sum())}, worse {int((diff > 0).sum())}, "
        f"ties {int((diff == 0).sum())}"
    )


if __name__ == "__main__":
    main()
