import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call
from scipy.stats import false_discovery_control, mannwhitneyu, pearsonr, spearmanr, wilcoxon
from tqdm import tqdm

ROOT = Path(os.environ.get("PROJECT_ROOT", "/workspaces/project130-b2"))
OUT = ROOT / "outputs" / "gigaam_split2" / "analysis"
TRAIN = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18]
UNSEEN = [3, 13, 19, 20]
VOWELS = set("аеёиоуыэюя")
# sex -> pitch floor, pitch ceiling, maximum formant (usual Praat settings)
SEX_SETTINGS = {"М": (60.0, 300.0, 5000.0), "Ж": (90.0, 500.0, 5500.0)}
FEATURES = [
    "pause_fraction",
    "syll_rate",
    "voiced_fraction",
    "f0_median_st",
    "f0_range_st",
    "jitter_pct",
    "shimmer_pct",
    "hnr_db",
    "cpps_db",
    "f1_st",
    "f2_st",
    "f3_st",
    "f1_range_st",
    "f2_range_st",
    "f1f2_area_log",
    "spectral_balance_db",
    "dyn_range_db",
]


def semitones(hz) -> np.ndarray:
    return 12 * np.log2(np.asarray(hz, dtype=float) / 100.0)


def measure(path: str, sex: str, n_syllables: int) -> dict:
    """Praat measurements of one recording; a failed measurement stays NaN."""
    floor, ceiling, max_formant = SEX_SETTINGS[sex]
    sound = pm.Sound(str(ROOT / path)).convert_to_mono()
    out = dict.fromkeys(FEATURES, np.nan)
    out |= {"path": path, "sr": sound.sampling_frequency, "duration_s": sound.duration}

    intensity = sound.to_intensity(minimum_pitch=floor, time_step=0.01)
    int_t, int_db = intensity.xs(), intensity.values[0]
    p5, p95 = np.percentile(int_db, [5, 95])
    threshold = p95 - 25.0
    speech = int_db >= threshold
    out["dyn_range_db"] = p95 - p5
    span = np.flatnonzero(speech)
    speech_time = speech.sum() * 0.01
    if span.size:
        out["pause_fraction"] = 1 - speech[span[0] : span[-1] + 1].mean()
        out["syll_rate"] = n_syllables / speech_time

    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    pitch_t, f0 = pitch.xs(), pitch.selected_array["frequency"]
    is_speech = np.interp(pitch_t, int_t, int_db) >= threshold
    voiced = (f0 > 0) & is_speech
    out["voiced_fraction"] = voiced.sum() / max(is_speech.sum(), 1)
    if voiced.sum() < 10:
        return out

    st = semitones(f0[voiced])
    out["f0_median_st"] = np.median(st)
    out["f0_range_st"] = np.subtract(*np.percentile(st, [95, 5]))

    points = call(sound, "To PointProcess (periodic, cc)", floor, ceiling)
    out["jitter_pct"] = 100 * call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    out["shimmer_pct"] = 100 * call(
        [sound, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
    )
    harmonicity = sound.to_harmonicity_cc(
        time_step=0.01, minimum_pitch=floor, silence_threshold=0.1, periods_per_window=1.0
    )
    out["hnr_db"] = call(harmonicity, "Get mean", 0, 0)
    cepstrogram = call(sound, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
    out["cpps_db"] = call(
        cepstrogram,
        "Get CPPS",
        "no",
        0.02,
        0.0005,
        60.0,
        330.0,
        0.05,
        "Parabolic",
        0.001,
        0.05,
        "Straight",
        "Robust",
    )

    formant = sound.to_formant_burg(
        time_step=0.01, max_number_of_formants=5, maximum_formant=max_formant
    )
    times = pitch_t[voiced]
    tracks = np.array(
        [[formant.get_value_at_time(i, t) for t in times] for i in (1, 2, 3)], dtype=float
    )
    tracks = semitones(np.where(tracks > 0, tracks, np.nan))
    out["f1_st"], out["f2_st"], out["f3_st"] = np.nanmedian(tracks, axis=1)
    out["f1_range_st"] = np.subtract(*np.nanpercentile(tracks[0], [95, 5]))
    out["f2_range_st"] = np.subtract(*np.nanpercentile(tracks[1], [95, 5]))
    both = tracks[:2][:, ~np.isnan(tracks[:2]).any(axis=0)]
    if both.shape[1] > 10:
        out["f1f2_area_log"] = 0.5 * np.log(np.linalg.det(np.cov(both)))

    spectrogram = sound.to_spectrogram(
        window_length=0.025, maximum_frequency=sound.sampling_frequency / 2, time_step=0.01
    )
    spec_t, spec_f = spectrogram.xs(), spectrogram.ys()
    frames = np.interp(spec_t, int_t, int_db) >= threshold
    power = spectrogram.values[:, frames].mean(axis=1)
    low, high = power[spec_f < 1000].sum(), power[(spec_f >= 1000) & (spec_f < 5000)].sum()
    out["spectral_balance_db"] = 10 * np.log10(high / low)
    return out


def _measure_job(job: tuple[str, str, int]) -> dict:
    try:
        return measure(*job)
    except (pm.PraatError, ValueError, np.linalg.LinAlgError) as err:  # keep the corpus going
        return {"path": job[0], "error": repr(err)}


def load_pairs() -> pd.DataFrame:
    df = pd.read_excel(ROOT / "data" / "pair_dataset.ods", engine="odf").dropna()
    df = df.rename(columns={"Пол": "sex"})
    df["speaker"] = df["speaker"].astype(int)
    df["sex"] = df["sex"].str.strip()
    texts = pd.read_excel(ROOT / "data" / "sentence-text.ods", engine="odf")
    syllables = {
        str(int(r.sentence)): sum(c in VOWELS for c in str(r.text).lower())
        for r in texts.itertuples()
    }
    df["sentence"] = df["before"].map(lambda p: Path(p).stem)
    df["n_syllables"] = df["sentence"].map(syllables)
    for side in ("before", "after"):
        df[f"{side}_date"] = pd.to_datetime(
            df[side].map(lambda p: Path(p).parent.name), format="%d.%m.%Y", errors="coerce"
        )
    return df


def measure_all(df: pd.DataFrame) -> pd.DataFrame:
    jobs = {p: (p, r.sex, r.n_syllables) for r in df.itertuples() for p in (r.before, r.after)}
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(
            tqdm(pool.map(_measure_job, jobs.values(), chunksize=8), total=len(jobs), desc="Praat")
        )
    return pd.DataFrame(rows)


def split_half(pairs: pd.DataFrame, feature: str) -> float:
    """Spearman-Brown split-half reliability of a patient's delta (odd vs even phrases)."""
    odd = pairs["sentence"].astype(int) % 2 == 1
    a = pairs[odd].groupby("speaker")[feature].mean()
    b = pairs[~odd].groupby("speaker")[feature].mean()
    rho = spearmanr(a, b.loc[a.index], nan_policy="omit").statistic
    return float(2 * rho / (1 + rho))


def shift_tables(speakers: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unseen patients against the training range. Every training patient is also compared with
    the other 15 (leave-one-out): this is the baseline of how unusual a patient normally looks."""

    def profile(spk: int, ref: pd.DataFrame) -> dict:
        center, values = ref.median(), speakers.loc[spk, features].astype(float)
        scale = 1.4826 * (ref - center).abs().median()
        outside = (values < ref.min()) | (values > ref.max())
        std = ref.std().replace(0, np.nan)
        distance = (((ref - values) / std) ** 2).mean(axis=1) ** 0.5
        return {
            "speaker": spk,
            "group": "unseen" if spk in UNSEEN else "train",
            "n_outside": int(outside.sum()),
            "outside": ",".join(outside[outside].index),
            "max_abs_z": float(((values - center) / scale).abs().max()),
            "nearest_distance": float(distance.min()),
            "nearest_patient": int(distance.idxmin()),
        }

    train = speakers.loc[TRAIN, features].astype(float)
    rows = [profile(s, train) for s in UNSEEN]
    rows += [profile(s, train.drop(index=s)) for s in TRAIN]
    summary = pd.DataFrame(rows)
    z = (speakers.loc[UNSEEN, features].astype(float) - train.median()) / (
        1.4826 * (train - train.median()).abs().median()
    )
    return summary, z


def partial_spearman(x: pd.Series, y: pd.Series, control: pd.DataFrame) -> tuple[float, float]:
    """Spearman of x and y with the ranks of the controls regressed out of both."""
    design = np.column_stack([np.ones(len(x)), control.rank().to_numpy()])

    def residual(v: pd.Series) -> np.ndarray:
        r = v.rank().to_numpy()
        return r - design @ np.linalg.lstsq(design, r, rcond=None)[0]

    test = pearsonr(residual(x), residual(y))
    return float(test.statistic), float(test.pvalue)


def bootstrap_ci(x: pd.Series, y: pd.Series, n: int = 5000, seed: int = 555) -> tuple[float, float]:
    """95% interval of Spearman rho, resampling patients."""
    rng = np.random.default_rng(seed)
    x, y = x.to_numpy(), y.to_numpy()
    rhos = [
        spearmanr(x[idx], y[idx]).statistic
        for idx in (rng.integers(0, len(x), len(x)) for _ in range(n))
    ]
    return tuple(np.nanpercentile(rhos, [2.5, 97.5]).round(2))


def checks(speakers: pd.DataFrame, pairs: pd.DataFrame, summary: pd.DataFrame):
    """Is the shift real, and are the links with severity explained by something else."""
    sev = speakers["cer_post_real"]
    print("\n=== Checks ===")
    unseen, train = summary[summary["group"] == "unseen"], summary[summary["group"] == "train"]
    for col in ("n_outside", "nearest_distance", "max_abs_z"):
        test = mannwhitneyu(unseen[col], train[col])
        print(
            f"{col}: unseen median {unseen[col].median():.2f}, train median "
            f"{train[col].median():.2f}, train range {train[col].min():.2f}-{train[col].max():.2f}, "
            f"Mann-Whitney p={test.pvalue:.3f}"
        )
    distance = summary.set_index("speaker")["nearest_distance"].loc[speakers.index]
    test = spearmanr(distance, sev)
    print(f"severity vs unusualness, all: rho={test.statistic:.2f} p={test.pvalue:.3f}")
    test = spearmanr(speakers.loc[TRAIN, "cer_post_real"], speakers.loc[TRAIN, "acc_head"])
    print(f"train: severity vs unit acc: rho={test.statistic:.2f} p={test.pvalue:.3f}")
    print("unseen, by severity:")
    print(
        speakers.loc[UNSEEN, ["cer_post_real", "acc_head", "cer_head"]]
        .sort_values("cer_post_real")
        .round(3)
    )

    for feature in ("f2_st", "dyn_range_db"):
        rho = spearmanr(speakers[feature], sev).statistic
        print(
            f"{feature} vs severity: rho={rho:.2f}, 95% CI {bootstrap_ci(speakers[feature], sev)}"
        )
    male = (speakers["sex"] == "М").astype(float).rename("male")
    controls = {
        "dyn_range": speakers[["dyn_range_db"]],
        "sex": male.to_frame(),
        "dyn_range+sex": pd.concat([speakers["dyn_range_db"], male], axis=1),
    }
    for name, control in controls.items():
        rho, p = partial_spearman(speakers["f2_st"], sev, control)
        print(f"f2_st vs severity | {name}: rho={rho:.2f} p={p:.4f}")
    rho, p = partial_spearman(speakers["dyn_range_db"], sev, speakers[["f2_st"]])
    print(f"dyn_range_db vs severity | f2_st: rho={rho:.2f} p={p:.4f}")
    test = mannwhitneyu(sev[male == 1], sev[male == 0])
    print(
        f"severity median M={sev[male == 1].median():.3f} F={sev[male == 0].median():.3f} p={test.pvalue:.3f}"
    )
    test = spearmanr(speakers["gap_days"], sev)
    print(
        f"severity vs days since the before session: rho={test.statistic:.2f} p={test.pvalue:.3f}"
    )

    within = pairs[["f2_st", "dyn_range_db", "cer_post_real"]].copy()
    for key in (pairs["speaker"], pairs["sentence"]):
        within -= within.groupby(key).transform("mean")
    ok = within.notna().all(axis=1)
    for feature in ("f2_st", "dyn_range_db"):
        rho = spearmanr(within.loc[ok, feature], within.loc[ok, "cer_post_real"]).statistic
        print(
            f"within patient and phrase, {feature} vs CER: rho={rho:.2f} (n={ok.sum()}, pairs are not independent)"
        )

    sessions = (
        pairs.groupby(["speaker", "after_date"])[["cer_post_real", "f2_st", "dyn_range_db"]]
        .mean()
        .reset_index()
        .sort_values("after_date")
    )
    first = sessions.groupby("speaker").first()
    last = sessions.groupby("speaker").last()
    several = sessions.groupby("speaker").size().loc[lambda n: n >= 2].index
    for col in ("cer_post_real", "f2_st", "dyn_range_db"):
        diff = last.loc[several, col] - first.loc[several, col]
        print(
            f"last - first session, {col}: median {diff.median():.3f}, "
            f"Wilcoxon p={wilcoxon(diff).pvalue:.3f} (n={len(several)} patients)"
        )


def session_effects(pairs: pd.DataFrame):
    """The sessions after the operation of one patient, first against last. Session order is known
    in advance, so splitting by it does not select recordings by their CER. Exploratory: the split
    was chosen after seeing the per-session table."""
    pairs = pairs.copy()
    adapt = pd.read_csv(OUT.parent / "unit_head_adapt" / "items.csv")
    adapt["sentence"] = adapt["sentence"].astype(str)
    adapt["cer_adapted"] = adapt["cer_adapted"].clip(upper=1)
    pairs = pairs.merge(
        adapt[["speaker", "sentence", "after", "cer_adapted"]],
        on=["speaker", "sentence", "after"],
        how="left",
    )
    pairs["session"] = pairs.groupby("speaker")["after_date"].rank(method="dense").astype(int)
    pairs["n_sessions"] = pairs.groupby("speaker")["session"].transform("max")
    columns = ["cer_post_real", "cer_head", "cer_adapted", "cer_ceiling", "acc_head", *FEATURES]
    sessions = pairs.groupby(["speaker", "session", "after_date"])[columns].mean().reset_index()
    sessions["gap_days"] = (
        sessions["after_date"]
        - sessions["speaker"].map(pairs.groupby("speaker")["before_date"].first())
    ).dt.days
    sessions["n_pairs"] = pairs.groupby(["speaker", "session", "after_date"]).size().to_numpy()
    sessions.to_csv(OUT / "defect_sessions.csv", index=False)
    print("\n=== Sessions after the operation ===")
    print(
        sessions[
            [
                "speaker",
                "session",
                "gap_days",
                "n_pairs",
                "cer_post_real",
                "cer_head",
                "cer_adapted",
                "cer_ceiling",
                "acc_head",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    several = sessions.groupby("speaker").filter(lambda g: len(g) >= 2)
    first = several.groupby("speaker").first()
    last = several.groupby("speaker").last()
    print(
        f"\nFirst vs last, {len(first)} patients: CER {first['cer_post_real'].mean():.3f} -> "
        f"{last['cer_post_real'].mean():.3f}, lower in "
        f"{int((last['cer_post_real'] < first['cer_post_real']).sum())}, "
        f"Wilcoxon p={wilcoxon(last['cer_post_real'] - first['cer_post_real']).pvalue:.5f}"
    )
    rows = []
    for feature in FEATURES:
        change = last[feature] - first[feature]
        rows.append(
            {"feature": feature, "median_change": change.median(), "p": wilcoxon(change).pvalue}
        )
    table = pd.DataFrame(rows)
    table["p_fdr"] = false_discovery_control(table["p"])
    print(table.sort_values("p").head(5).round(3).to_string(index=False))

    for name, group in (("train", TRAIN), ("unseen", UNSEEN)):
        for label, part in (("first", first), ("last", last)):
            part = part[part.index.isin(group)]
            print(
                f"{name}, {label}: n={len(part)} post_real {part['cer_post_real'].mean():.3f}, "
                f"head {part['cer_head'].mean():.3f}, ceiling {part['cer_ceiling'].mean():.3f}"
            )

    print("\nUnseen patients, phrase-level Wilcoxon against post_real (p without correction):")
    rows = []
    for speaker in UNSEEN:
        for session in sorted(pairs.loc[pairs["speaker"] == speaker, "session"].unique()):
            part = pairs[(pairs["speaker"] == speaker) & (pairs["session"] == session)]
            row = {"speaker": speaker, "session": session, "n": len(part)}
            for col in ("cer_head", "cer_adapted"):
                diff = part[col] - part["cer_post_real"]
                row[f"{col}_minus_post"] = diff.mean()
                row[f"{col}_better"] = int((diff < 0).sum())
                row[f"{col}_worse"] = int((diff > 0).sum())
                row[f"{col}_p"] = wilcoxon(diff[diff != 0]).pvalue
            rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def defect_summary(speakers: pd.DataFrame, files: pd.DataFrame, pairs: pd.DataFrame):
    """How the defect looks: typical change per feature across patients and by severity."""
    rows = []
    for feature in FEATURES:
        delta = speakers[feature]
        q1, med, q3 = delta.quantile([0.25, 0.5, 0.75])
        rows.append(
            {
                "feature": feature,
                "median": med,
                "q1": q1,
                "q3": q3,
                "min": delta.min(),
                "max": delta.max(),
                "n_up": int((delta > 0).sum()),
                "n_down": int((delta < 0).sum()),
                "p": wilcoxon(delta).pvalue,
            }
        )
    table = pd.DataFrame(rows)
    table["p_fdr"] = false_discovery_control(table["p"])
    table.to_csv(OUT / "defect_summary.csv", index=False)
    print("\n=== Change after the operation across 20 patients (patient means) ===")
    print(table.round(3).to_string(index=False))

    groups = pd.qcut(speakers["cer_post_real"], 3, labels=["mild", "moderate", "severe"])
    print("\nBy severity tertile:")
    print(
        groups.groupby(groups, observed=True).apply(lambda g: sorted(g.index.tolist())).to_string()
    )
    print(
        speakers.groupby(groups, observed=True)[["cer_post_real", *FEATURES]]
        .median()
        .T.round(2)
        .to_string()
    )

    measured = files.set_index("path")
    print("\nDuration, median per patient of pair ratio after/before:")
    ratio = (
        measured.loc[pairs["after"], "duration_s"].to_numpy()
        / measured.loc[pairs["before"], "duration_s"].to_numpy()
    )
    print(
        pd.Series(ratio)
        .groupby(pairs["speaker"].to_numpy())
        .median()
        .describe()
        .round(3)
        .to_string()
    )


def plot_defect_profile(speakers: pd.DataFrame):
    """Heatmap: change per patient, patients by severity. Scaled by the spread around zero, so the
    sign and zero keep their meaning and features with different units share one colour scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = {
        "syll_rate": "Темп, слог/с",
        "pause_fraction": "Доля пауз",
        "voiced_fraction": "Доля озвученной речи",
        "f0_median_st": "F0, медиана",
        "f0_range_st": "F0, размах",
        "jitter_pct": "Jitter",
        "shimmer_pct": "Shimmer",
        "hnr_db": "HNR",
        "cpps_db": "CPPS",
        "f1_st": "F1, медиана",
        "f2_st": "F2, медиана",
        "f3_st": "F3, медиана",
        "f1_range_st": "F1, размах",
        "f2_range_st": "F2, размах",
        "f1f2_area_log": "Площадь F1–F2",
    }
    order = speakers.sort_values("cer_post_real")
    values = order[list(names)].astype(float)
    scaled = values / (values**2).mean() ** 0.5
    cmap = LinearSegmentedColormap.from_list("defect", ["#2a78d6", "#f0efec", "#eb6834"])
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    image = ax.imshow(scaled.T, cmap=cmap, vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(
        range(len(order)),
        [f"{s}\n{c:.2f}" for s, c in zip(order.index, order["cer_post_real"], strict=True)],
        fontsize=8,
    )
    ax.set_yticks(range(len(names)), names.values(), fontsize=9)
    ax.set_xlabel(
        "Пациент и CER записи после операции (лёгкий дефект слева, тяжёлый справа)", fontsize=9
    )
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    bar.set_label("Изменение: «после» минус «до», в единицах разброса признака", fontsize=8)
    bar.ax.tick_params(labelsize=8)
    out = ROOT / "docs" / "report_figures" / "fig9_defect_profile.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_pairs()
    files = measure_all(df)
    files.to_csv(OUT / "defect_files.csv", index=False)
    files = files.reindex(columns=[*files.columns.difference(["error"]), "error"])
    failed = files[files["error"].notna()]
    print(f"Recordings: {len(files)}, failed: {len(failed)}")
    print(failed[["path", "error"]].head(10).to_string())
    print("Sample rates:", files["sr"].value_counts().to_dict())
    print("NaN share:", files[FEATURES].isna().mean().round(3).to_dict())

    by_path = files.set_index("path")[FEATURES]
    pairs = df[
        ["speaker", "sex", "sentence", "before", "after", "before_date", "after_date"]
    ].copy()
    delta = by_path.loc[df["after"]].to_numpy() - by_path.loc[df["before"]].to_numpy()
    pairs[FEATURES] = delta
    pairs["gap_days"] = (pairs["after_date"] - pairs["before_date"]).dt.days

    items = pd.read_csv(OUT / "items.csv")
    keys = ["speaker", "sentence", "after"]
    items["sentence"] = items["sentence"].astype(str)
    for col in ("cer_post_real", "cer_ceiling", "cer_head"):
        items[col] = items[col].clip(upper=1)
    pairs = pairs.merge(
        items[[*keys, "cer_post_real", "cer_ceiling", "cer_head", "acc_head", "dtw_cost"]],
        on=keys,
        how="left",
    )
    pairs.to_csv(OUT / "defect_pairs.csv", index=False)
    print("Pairs without CER:", int(pairs["cer_post_real"].isna().sum()))

    numeric = [
        *FEATURES,
        "gap_days",
        "cer_post_real",
        "cer_ceiling",
        "cer_head",
        "acc_head",
        "dtw_cost",
    ]
    speakers = pairs.groupby("speaker")[numeric].mean()
    speakers["sex"] = pairs.groupby("speaker")["sex"].first()
    speakers["n_sessions"] = pairs.groupby("speaker")["after"].apply(
        lambda s: s.map(lambda p: Path(p).parent.name).nunique()
    )
    speakers.to_csv(OUT / "defect_speakers.csv")

    before = files[files["path"].isin(df["before"])].merge(
        df.drop_duplicates("before")[["before", "sex"]], left_on="path", right_on="before"
    )
    print("\n=== Before the operation, by sex (sanity) ===")
    print(
        before.groupby("sex")[["f0_median_st", "f1_st", "f2_st", "f3_st", "hnr_db"]]
        .median()
        .round(2)
    )

    rows = []
    for feature in FEATURES:
        test = spearmanr(speakers[feature], speakers["cer_post_real"], nan_policy="omit")
        rows.append(
            {
                "feature": feature,
                "split_half": split_half(pairs, feature),
                "median_delta": speakers[feature].median(),
                "rho_severity": test.statistic,
                "p": test.pvalue,
            }
        )
    table = pd.DataFrame(rows)
    table["p_fdr"] = false_discovery_control(table["p"])
    table.to_csv(OUT / "defect_features.csv", index=False)
    print("\n=== Features: reliability and link with severity (n=20) ===")
    print(table.round(3).to_string(index=False))

    summary, z = shift_tables(speakers, FEATURES)
    summary.to_csv(OUT / "defect_shift.csv", index=False)
    z.to_csv(OUT / "defect_unseen_z.csv")
    print("\n=== Patients against the training range ===")
    print(
        summary.merge(speakers[["cer_post_real", "acc_head"]], left_on="speaker", right_index=True)
        .round(3)
        .to_string(index=False)
    )
    print("\n=== Unseen patients, robust z against training ===")
    print(z.T.round(1).to_string())
    checks(speakers, pairs, summary)
    session_effects(pairs)
    defect_summary(speakers, files, pairs)
    plot_defect_profile(speakers)
    print("\n=== Delta per patient, by severity ===")
    print(
        speakers.sort_values("cer_post_real")[["cer_post_real", "gap_days", *FEATURES]]
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
