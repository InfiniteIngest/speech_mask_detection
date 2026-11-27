import pandas as pd
from pathlib import Path

SIZES = {
    "train": 8000,
    "validation": 1000,
    "test": 3000
    }


def load_metadata(root, split):
    root = Path(root)
    columns = ["name"] if split == "test" else ["name", "label"]
    # Read metadata.
    frame = pd.read_csv(root / f"{split}.csv", header=None, dtype={0:str}, names=columns)
    folder = root / split / split
    # Check correspondence with WAV files.
    frame["path"] = frame.name.map(lambda name: folder / name)
    return frame


def load_template(root):
    root = Path(root)
    # Validate template.
    template = pd.read_csv(root / "sample_submission.txt", dtype={"name":str})
    return template


def require(condition, message):
    if not condition:
        raise Exception(message)


def validate_submission(submission, template):
    submission_columns = ["name", "label"]
    require(list(submission.columns) == submission_columns, "Should be name,label!")
    template_names = template.name.to_list()
    require(submission.name.to_list() == template_names, "Wrong template!")


def export_submission(predictions, template, path):
    # Load predictions into sample_submission.txt template. Handle alignment using WAV filenames.
    submission = template.assign(label=predictions.reindex(template.name).to_numpy())
    # Check submission columns and template.
    validate_submission(submission, template)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    return submission