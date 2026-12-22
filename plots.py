import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib as plt
plt.use("Agg")
import matplotlib.pyplot as pyplot


def save_plot(fig, output, name):
    path = output / f"{name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    pyplot.close(fig)
    print(path)


# CV + validation:
def plot_metrics(ax, results, labels):
    metrics = ["accuracy","mean_f1_score","precision_0","recall_0","f1_score_0","precision_1","recall_1","f1_score_1"]
    names = ["Acc.","Macro F1","P0","R0","F1 (0)","P1","R1","F1 (1)"]

    values = results[metrics].to_numpy()
    img = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0.5, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names)),names,rotation=45,ha="right")
    ax.set_yticks(range(len(labels)),labels)
    return img


def plot_cv(folder, runs, output):
    cv = pd.read_csv(folder / "cv_results.csv")
    cv = cv.merge(runs,on=["run_id","model","features"],validate="one_to_one")

    # Config nr. = row nr. in cv_results.csv (excluding the header).
    labels = []
    for i, row in enumerate(cv.itertuples(),1):
        label = f"{i}. {row.model}"
        if row.features == "mfcc_summary":
            label += " (MFCC)"
        labels.append(label)

    fig, axes = pyplot.subplots(1,2,figsize=(10,max(4,len(cv)*0.28)),sharey=True)
    axes[0].errorbar(cv.cv_mean,range(len(cv)),xerr=cv.cv_std,fmt=".",capsize=3)
    axes[0].set_xlabel("CV accuracy ± SD")

    # Metrics for all out-of-fold predictions:
    img = plot_metrics(axes[1],cv,labels)
    fig.colorbar(img,ax=axes[1])
    save_plot(fig,output,folder.name+"_cv")


def plot_confusion(folder, valid, output):
    fig, axes = pyplot.subplots(1,len(valid),figsize=(3*len(valid),3),sharey=True)
    axes[0].set_ylabel("Actual")

    for ax, row in zip(axes,valid.itertuples()):
        path = folder / "experiments" / row.run_id / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf8"))
        matrix = np.array(metrics["confusion_matrix"])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=matrix.sum(axis=1).max())
        ax.set_xticks([0,1])
        ax.set_yticks([0,1])
        ax.set_title(row.model)
        ax.set_xlabel("Predicted")

        for i,j in np.ndindex(2,2):
            color = "white" if matrix[i,j] > matrix.sum(axis=1).max()*0.6 else "black"
            ax.text(j,i,matrix[i,j],ha="center",va="center",color=color)

    save_plot(fig,output,folder.name+"_confusion")


def plot_experiments(artifacts, output):
    results = []
    labels = []

    for nr in [1,2]:
        for version in ["legacy","absolute"]:
            folder = experiment_folder(artifacts,nr,version)
            runs = pd.read_csv(folder / "experiments" / "experiments.csv")
            plot_cv(folder,runs,output)

            # Both split strategies refer to the same validation DB.
            valid = runs[runs.split_strategy.isin(["validation","official_validation"])]
            plot_confusion(folder,valid,output)
            results.append(valid)

            v = "V1" if version == "legacy" else "V2"
            for model in valid.model:
                labels.append(f"Exp. {nr} {v}  {model}")

    fig, ax = pyplot.subplots(figsize=(7,5))
    img = plot_metrics(ax,pd.concat(results),labels)
    fig.colorbar(img,ax=ax)
    save_plot(fig,output,"validation_metrics")


def experiment_folder(artifacts, nr, version):
    folder = artifacts / f"experiment_{nr}"
    if version == "legacy" and folder.is_dir():
        return folder
    return artifacts / f"experiment_{nr}_{version}"


# -----------------------------------------------------------------------------------------------------------------


# Full validation cache from experiment 2 (experiment 1 doesn't acc require frame-level features):
def validation_features(data, artifacts, version):
    legacy = version == "legacy"
    folder = experiment_folder(artifacts,2,version)
    cache = folder / "cache"
    feature_v = "MFCC20-Mel64-V1_RMS40" if legacy else "Spectral-V2-MFCC32-Mel128-absolute_STFT-RMS40"
    filename = f"validation_{feature_v}_True_True.npz"
    for path in [cache / filename, artifacts / "cache" / filename]:
        if path.exists():
            valid = pd.read_csv(folder / "validation_audio_errors.csv",index_col="name")
            with np.load(path) as npz:
                names = npz["names"]
                labels = valid.loc[names,"label"]
                size = 20*4 if legacy else 32*8*3
                return labels, npz["extended"][:,:size], npz["mfcc_frames"], npz["log_mel"]

    if not (data / "validation.txt").exists():
        print(f"Skipping {version} features. Missing {filename} and {data / 'validation.txt'}.")
        return None

    from audio_processing import load_features
    features, labels, _, _ = load_features(data, cache, split="validation", include_frames=True,
                                           legacy=legacy, n_mfcc=32, n_mels=128, mel_ref="absolute")
    return labels, features["mfcc_summary"].to_numpy(), features["mfcc_frames"], features["log_mel"]


# First WAV from each class:
def plot_frames(labels, mfcc, mel, version, output):
    indices = []
    for c in [0,1]:
        i = np.where(labels==c)[0][0]
        indices.append(i)
        print(version,c,labels.index[i])

    mel = mel[indices]
    mfcc = mfcc[indices]
    fig, axes = pyplot.subplots(3,2,figsize=(10,7),sharex=True,sharey="row",
                               height_ratios=[3,1,3],layout="constrained")

    # C0 has its own plot bc of the difference in magnitude.
    limit = np.nanmax(np.abs(mfcc[:,:,1:]))
    for c in [0,1]:
        axes[0,c].set_title(f"Class {c}")
        spec = axes[0,c].imshow(mel[c],origin="lower",aspect="auto",cmap="magma",
                                vmin=mel.min(),vmax=mel.max(),interpolation="nearest")
        axes[1,c].plot(mfcc[c,:,0])

        # NaNs = frames excluded by the RMS filter.
        vals = mfcc[c,:,1:].T
        img = axes[2,c].imshow(vals,origin="lower",aspect="auto",cmap="coolwarm",
                               vmin=-limit,vmax=limit,interpolation="nearest",
                               extent=(-0.5,len(vals.T)-0.5,0.5,len(vals)+0.5))

    axes[0,0].set_ylabel("Mel band")
    axes[1,0].set_ylabel("C0")
    axes[2,0].set_ylabel("MFCC")
    fig.supxlabel("Frame")
    fig.colorbar(spec,ax=axes[0],label="dB")
    fig.colorbar(img,ax=axes[2])
    save_plot(fig,output,version+"_log_mel_mfcc")


# Mean of each WAV stat per class:
def plot_stats(labels, summary, version, output):
    stats = ["Mean","Std","P10","P90"]
    groups = ["MFCC"]
    if version == "absolute":
        stats += ["P25","Median","P75","IQR"]
        groups += ["Delta","Delta2"]

    # Same order as in extract_features() + summarize():
    values = summary.reshape(len(labels),len(groups),-1,len(stats))
    class_0 = values[labels==0].mean(axis=0)
    class_1 = values[labels==1].mean(axis=0)
    indices = np.arange(1,values.shape[2])

    for i,group in enumerate(groups):
        fig, axes = pyplot.subplots(len(stats)//2,2,figsize=(10,len(stats)+1),sharex=True)
        for j,stat in enumerate(stats):
            ax = axes.flat[j]
            ax.plot(indices,class_0[i,1:,j],".-",label="Class 0")
            ax.plot(indices,class_1[i,1:,j],".--",label="Class 1")
            ax.set_title(stat)
            ax.set_xticks(range(1,len(indices)+1,3))

        axes[0,0].legend()
        fig.supxlabel(group+" index")
        fig.tight_layout()
        save_plot(fig,output,f"{version}_{group.lower()}_stats")

    # Same stats for C0:
    fig, axes = pyplot.subplots(len(groups),1,figsize=(8,2.6*len(groups)),sharex=True,squeeze=False)
    for i,group in enumerate(groups):
        ax = axes[i,0]
        x = np.arange(len(stats))
        ax.bar(x-0.2,class_0[i,0],width=0.4,label="Class 0")
        ax.bar(x+0.2,class_1[i,0],width=0.4,label="Class 1")
        ax.set_xticks(x,stats)
        ax.set_ylabel(group+" C0")

    axes[0,0].legend()
    fig.tight_layout()
    save_plot(fig,output,version+"_c0_stats")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("data",type=Path,nargs="?",default=root / "data")
    parser.add_argument("--artifacts",type=Path,default=root / "artifacts")
    args = parser.parse_args()

    output_dir = args.artifacts / "plots"
    output_dir.mkdir(parents=True,exist_ok=True)
    plot_experiments(args.artifacts,output_dir)
    for version in ["legacy","absolute"]:
        features = validation_features(args.data,args.artifacts,version)
        if features is not None:
            labels, summary, mfcc, mel = features
            plot_frames(labels,mfcc,mel,version,output_dir)
            plot_stats(labels,summary,version,output_dir)
