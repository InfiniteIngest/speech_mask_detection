import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as plt
plt.use("Agg")
from matplotlib.figure import Figure

MODELS = {"knn":"k-NN", "linear_svm":"Linear SVM", "rbf_svm":"RBF-SVM", "catboost":"CatBoost", "cnn":"CNN", "2_gmm":"2-GMM", "ensemble":"Ensemble"}
METRICS = ["accuracy","mean_f1_score","precision_0","recall_0","f1_score_0","precision_1","recall_1","f1_score_1"]
COLUMNS = ["Accuracy","Macro F1","Prec. 0","Recall 0","F1 (0)","Prec. 1","Recall 1","F1 (1)"]
COLORS = ["#146588","#b84620"]


def save_plot(fig, output, name):
    path = output / f"{name}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.2)
    fig.clear()
    print(path)


# CV results that includes all of the hyperparameter configs (even the ones excluded from the validation):
def config_name(row):
    params = json.loads(row.params)
    model = MODELS[row.model]
    if row.features == "mfcc_summary":
        model += " (MFCC)"
    if row.features == "extended_summary":
        model += " (extended)"

    keys = {"n_neighbors":"k", "C":"C", "gamma":"γ", "iterations":"trees", "depth":"depth", "learning_rate":"lr", "pool_freq":"pool", "n_components":"K", "trim":"trim"}
    settings = []
    for key, name in keys.items():
        if key == "gamma" and row.model == "linear_svm":
            continue
        if key in params:
            settings.append(f"{name}={params[key]}")
    return model + "   " + "   ".join(settings)


# %s for classification metrics + counts for confusion matrices:
def plot_matrix(ax, values, rows, columns, counts=False):
    if counts:
        img = ax.imshow(values, cmap="Blues", vmin=0, vmax=values.sum(axis=1).max())
    else:
        img = ax.imshow(values, cmap="YlGnBu", vmin=0.5, vmax=0.9, aspect="auto")

    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=8)
    for (i,j), value in np.ndenumerate(values):
        color = "white" if img.norm(value) > 0.63 else "#14283a"
        label = str(int(value)) if counts else f"{100*value:.2f}"
        ax.text(j,i,label,ha="center",va="center",color=color,fontsize=10)


def plot_metrics(results, rows, output, name, title, cv=False):
    columns = COLUMNS.copy()
    metrics = METRICS.copy()
    if cv:
        columns = ["CV mean","CV SD","OOF acc."] + columns[1:]
        metrics = ["cv_mean","cv_std"] + metrics
    fig = Figure(figsize=(16 if cv else 12, 1.8+0.41*len(rows)), layout="constrained")
    ax = fig.subplots()
    plot_matrix(ax, results[metrics].to_numpy(), rows, columns)
    ax.xaxis.tick_top()
    ax.set_title(title, loc="left", pad=18)
    if cv:
        ax.set_xlabel("3-fold accuracy mean and SD (percentage points)   |   Remaining metrics use pooled out-of-fold predictions.")
    else:
        ax.set_xlabel("0 and 1 denote the actual class labels used for per-class metrics.")
    save_plot(fig,output,name)


def plot_confusion(valid, folder, output, title):
    fig = Figure(figsize=(3.6*len(valid),4.2), layout="constrained")
    axes = fig.subplots(1,len(valid),squeeze=False)[0]
    fig.suptitle(f"{title}   /   Validation confusion matrices", fontsize=15, weight="bold")
    for ax, row in zip(axes,valid.itertuples()):
        path = folder / "experiments" / row.run_id / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf8"))
        matrix = np.array(metrics["confusion_matrix"])
        plot_matrix(ax,matrix,["0","1"],["0","1"],counts=True)
        ax.set_title(f"{MODELS[row.model]}   ·   {row.accuracy:.1%}")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
    save_plot(fig,output,folder.name+"_confusion")


def plot_experiments(artifacts, output):
    results = []
    labels = []
    for nr in [1,2]:
        for version in ["legacy","absolute"]:
            folder = experiment_folder(artifacts,nr,version)
            title = f"Experiment {nr}   /   {version.capitalize()}"
            runs = pd.read_csv(folder / "experiments" / "experiments.csv")
            cv = pd.read_csv(folder / "cv_results.csv")
            cv = cv.merge(runs[["run_id"]+METRICS], on="run_id", how="left", validate="one_to_one")
            cv = cv.sort_values("cv_mean",ascending=False)
            rows = [config_name(row) for row in cv.itertuples()]
            plot_metrics(cv,rows,output,folder.name+"_cv",title+"   /   Cross-validation (%)",cv=True)

            valid = runs[runs.split_strategy.isin(["validation","official_validation"])]
            valid = valid.sort_values("accuracy",ascending=False)
            plot_confusion(valid,folder,output,title)
            results.append(valid)
            for model in valid.model:
                labels.append(f"Exp. {nr}   /   {version}   /   {MODELS[model]}")

    plot_metrics(pd.concat(results),labels,output,"validation_metrics","Official validation   /   Classification metrics (%)")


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


# Plot all coefficients + separate C0 bc its magnitude can dwarf the other MFCCs in comparison:
def plot_frames(labels, mfcc, mel, version, output):
    indices = [np.flatnonzero(labels.to_numpy()==c)[0] for c in [0,1]]
    fig = Figure(figsize=(14,10), layout="constrained")
    axes = fig.subplots(3,2,height_ratios=[3,1,3])
    fig.suptitle(f"{version.capitalize()}   /   Log-Mel and MFCCs   ·   Validation examples",weight="bold",fontsize=16)
    limit = np.nanmax(np.abs(mfcc[indices,:,1:]))
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("#c6cbd2")
    for c,i in enumerate(indices):
        ax = axes[0,c]
        ax.set_title(f"Class {c}   /   {labels.index[i]}")
        spec = ax.imshow(mel[i],origin="lower",aspect="auto",cmap="magma",
                         vmin=mel[indices].min(),vmax=mel[indices].max())
        ax.set_ylabel("Mel band")
        ax = axes[1,c]
        ax.plot(mfcc[i,:,0],color=COLORS[c])
        ax.set_xlim(-0.5,mfcc.shape[1]-0.5)
        ax.set_ylabel("C0")
        ax = axes[2,c]
        img = ax.imshow(mfcc[i,:,1:].T,origin="lower",aspect="auto",cmap=cmap,vmin=-limit,vmax=limit,
                        extent=(-0.5,mfcc.shape[1]-0.5,0.5,mfcc.shape[2]-0.5),interpolation="nearest")
        ax.set_ylabel("MFCC index")
        ax.set_xlabel("Frame index (10 ms hop)   ·   Grey columns indicate RMS rejection")
    fig.colorbar(spec,ax=axes[0,:],label="Log-Mel power (dB)")
    fig.colorbar(img,ax=axes[2,:],label="MFCC value")
    save_plot(fig,output,version+"_log_mel_mfcc")


# summarize() stores stats per coefficient, V2 concatenates MFCC, delta and delta2 summaries.
def plot_stats(labels, summary, version, output):
    stats = ["Mean","Standard deviation","P10","P90"]
    groups = ["MFCC"]
    if version == "absolute":
        stats += ["P25","Median","P75","IQR"]
        groups += ["Delta","Delta2"]

    values = summary.reshape(len(labels),len(groups),-1,len(stats))
    means = [values[labels.to_numpy()==c].mean(axis=0) for c in [0,1]]
    indices = np.arange(1,values.shape[2])

    for g,group in enumerate(groups):
        fig = Figure(figsize=(14,3.3*(len(stats)//2)+1),layout="constrained")
        axes = fig.subplots(len(stats)//2,2)
        fig.suptitle(f"{version.capitalize()}   /   {group} statistics averaged over validation WAVs",fontsize=16,weight="bold")
        for j,stat in enumerate(stats):
            ax = axes.flat[j]
            for c in [0,1]:
                vals = means[c][g,:,j]
                ax.plot(indices,vals[1:],marker="o",ms=3,color=COLORS[c],label=f"Class {c}   (C0 = {vals[0]:.3g})")
            ax.set_title(stat,loc="left")
            ax.set_xticks(indices[::2])
            ax.set_xlabel("MFCC index")
            ax.grid(axis="y",alpha=0.25)
            ax.legend(fontsize=9,ncol=2,frameon=False,loc="lower right",bbox_to_anchor=(1,1))
        save_plot(fig,output,f"{version}_{group.lower()}_stats")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("data",type=Path,nargs="?",default=root / "data")
    parser.add_argument("--artifacts",type=Path,default=root / "artifacts")
    args = parser.parse_args()

    output_dir = args.artifacts / "plots"
    output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "axes.titlecolor":"#183248"})
    plot_experiments(args.artifacts,output_dir)
    for version in ["legacy","absolute"]:
        features = validation_features(args.data,args.artifacts,version)
        if features is not None:
            labels, summary, mfcc, mel = features
            plot_frames(labels,mfcc,mel,version,output_dir)
            plot_stats(labels,summary,version,output_dir)
