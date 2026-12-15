from pathlib import Path

import pandas as pd

df = pd.read_csv("data/raw/ESC-50-master/meta/esc50.csv")
assert set(df["fold"]) == {1, 2, 3, 4, 5}

# Keep the official fold numbers and record our holdout partition separately.
manifest = df.copy()

manifest["split"] = "train"

manifest.loc[manifest["fold"] == 4, "split"] = "validation"
manifest.loc[manifest["fold"] == 5, "split"] = "test"

train_sources = set(manifest.loc[manifest["split"] == "train", "src_file"])
test_sources = set(manifest.loc[manifest["split"] == "test", "src_file"])

# Two validation clips share sources with test clips. Preserve the test fold
# and retain these validation entries in the manifest as excluded records.
validation_overlap = (
    (manifest["split"] == "validation") & manifest["src_file"].isin(train_sources | test_sources)
)
manifest.loc[validation_overlap, "split"] = "excluded"

validation_sources = set(
    manifest.loc[manifest["split"] == "validation", "src_file"]
)
assert train_sources.isdisjoint(validation_sources)
assert train_sources.isdisjoint(test_sources)
assert validation_sources.isdisjoint(test_sources)

for split_name in ["train", "validation", "test"]:
    subset = manifest[manifest["split"] == split_name]
    assert set(subset["target"]) == set(range(50))
    print(
        f"{split_name}: {len(subset)} clips, "
        f"{subset['target'].nunique()} classes"
    )

print("Source overlap between partitions: 0")
print("Excluded validation entries:")
print(manifest.loc[validation_overlap, ["filename", "category", "src_file"]])

output_path = Path("data/processed/esc50_splits.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
manifest.to_csv(output_path, index=False)
print("Saved:", output_path)
