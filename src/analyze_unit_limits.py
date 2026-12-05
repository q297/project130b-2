import functools
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import src.train_unit_head as tuh
from src.data.conversion_dataset import sentence_pairs
from src.data.unit_pairs import UnitPairDataset
from src.eval.metrics import cer
from src.models.unit_models import UnitHead

ROOT = Path(os.environ.get("PROJECT_ROOT", "/workspaces/project130-b2"))
RUN = ROOT / "outputs" / "gigaam_split2"
HEAD_CKPT = RUN / "unit_head" / "best_unit_head_cer.pt"
OUT = RUN / "analysis"
TRAIN = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18]
VAL, TEST = [3, 13], [19, 20]
MIX = [0.25, 0.5, 0.75]
SEED = 555

# one ASR / speaker model for all patients instead of one per UnitCerProbe
tuh.GigaAMASR = functools.cache(tuh.GigaAMASR)
tuh.SpeakerEmbedder = functools.cache(tuh.SpeakerEmbedder)


def split_of(speaker: int) -> str:
    return "test" if speaker in TEST else "val" if speaker in VAL else "train"


def transcribe_cer(probe, units: list[torch.Tensor]) -> list[float]:
    wavs = [probe.to_wav(probe.decode(u, i)) for i, u in enumerate(units)]
    hyps = probe.asr.transcribe(wavs)
    return [cer(r, h) for r, h in zip(probe.refs, hyps, strict=True)]


def unit_acc(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred == target).float().mean())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    head_ckpt = torch.load(HEAD_CKPT, map_location="cpu", weights_only=False)
    data_cfg = head_ckpt["data_cfg"]
    decoder, dec_ckpt = tuh.load_decoder(data_cfg["unit_decoder_ckpt"], device)
    head = UnitHead(**head_ckpt["model_kwargs"]).to(device)
    head.load_state_dict(head_ckpt["model"])
    cfg = SimpleNamespace(
        data_root=str(ROOT),
        sentence_texts_file=str(ROOT / "data" / "sentence-text.ods"),
        asr_model="v3_rnnt",
        sv_model="microsoft/wavlm-base-plus-sv",
        griffin_lim_iters=64,
    )

    items, mixes = [], []
    for speaker in TRAIN + VAL + TEST:
        ds = UnitPairDataset(
            sentence_pairs(str(ROOT / "data" / "pair_dataset.ods"), [speaker]),
            data_root=ROOT,
            featurizer_model=data_cfg["featurizer_model"],
            input_layers=data_cfg["input_layers"],
            align_layer=data_cfg["align_layer"],
            unit_layer=dec_ckpt["data_cfg"]["unit_layer"],
            centroids=dec_ckpt["centroids"],
            device=device,
            split_name=f"adapt_s{speaker}",  # same cache as adapt_unit_head
        )
        probe = tuh.UnitCerProbe(cfg, ds, decoder, dec_ckpt["data_cfg"]["n_mels"], device)
        preds = [probe.predict_units(head, i) for i in range(len(ds))]
        hyps = probe.asr.transcribe(probe.posts)
        frame = pd.DataFrame(
            {
                "speaker": speaker,
                "split": split_of(speaker),
                "sentence": [Path(p["before"]).stem for p in ds.pairs],
                "after": [p["after"] for p in ds.pairs],
                "dtw_cost": [it["dtw_cost"] for it in ds.items],
                "n_frames": [len(t) for t in ds.targets],
                "acc_head": [unit_acc(p, t) for p, t in zip(preds, ds.targets, strict=True)],
                "cer_post_real": [cer(r, h) for r, h in zip(probe.refs, hyps, strict=True)],
                "cer_ceiling": transcribe_cer(probe, ds.targets),
                "cer_head": transcribe_cer(probe, preds),
            }
        )
        items.append(frame)
        means = frame[["acc_head", "cer_post_real", "cer_ceiling", "cer_head"]].clip(upper=1)
        print(speaker, split_of(speaker), means.mean().round(3).to_dict(), flush=True)

        if speaker in TEST:
            gen = torch.Generator().manual_seed(SEED)
            for q in MIX:
                mixed = [
                    torch.where(torch.rand(len(t), generator=gen) < q, t, p)
                    for p, t in zip(preds, ds.targets, strict=True)
                ]
                errors = transcribe_cer(probe, mixed)
                accs = [unit_acc(m, t) for m, t in zip(mixed, ds.targets, strict=True)]
                mixes.append(
                    {
                        "speaker": speaker,
                        "q": q,
                        "acc": float(np.mean(accs)),
                        "cer": float(np.clip(errors, 0, 1).mean()),
                    }
                )
                print(mixes[-1], flush=True)
        pd.concat(items).to_csv(OUT / "items.csv", index=False)
        pd.DataFrame(mixes).to_csv(OUT / "mix.csv", index=False)
        del probe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
