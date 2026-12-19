# Data

The CSVs are not in this repo (they're large, and Kaggle's competition rules don't allow re-sharing them). Put these three files in this folder:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

## Download with the Kaggle CLI

1. Join the competition: <https://www.kaggle.com/competitions/playground-series-s6e11>
2. Get your API key from Kaggle → Settings → API → *Create New Token*, and put `kaggle.json` in `~/.kaggle/` (never commit it).
3. Run from the project root:

```bash
pip install kaggle
kaggle competitions download -c playground-series-s6e11 -p data
unzip data/playground-series-s6e11.zip -d data
```

Or download the files by hand from the competition's **Data** tab.
