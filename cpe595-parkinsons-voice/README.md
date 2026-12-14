# Parkinson's Voice Screening from Read Speech

CPE 595 Applied Machine Learning, final project (Fall 2026)
Team: Gwanghye (Jenny) Jeong, Jie Dai

Can a short recording of someone reading a passage show signs of Parkinson's disease (PD)?
We compare a large pretrained speech model (wav2vec 2.0) with classic acoustic features (pitch, jitter, shimmer, HNR, MFCC), using the same classifier and the same leave-one-subject-out test.

> Class project. Not a medical device and not a diagnosis.

## Data

[MDVR-KCL](https://zenodo.org/records/2867216) (King's College London): smartphone recordings of 37 English speakers reading *The North Wind and the Sun* plus a second text (21 healthy controls, 16 PD).
Audio is **not** included in this repository. Download it from Zenodo; `01_passage_clips.ipynb` does this automatically.

## Pipeline

```
reading recording
  -> Whisper word timestamps -> keep only the shared passage (The North Wind and the Sun)
  -> cut into 5 s clips (321 clips, 5-12 per person)
  -> features per clip:  wav2vec 2.0 base (768, frozen)  or  classic acoustic (17 / 32)
  -> logistic regression (median impute -> standardize -> C = 0.1, balanced classes)
  -> leave-one-subject-out (37 rounds), person score = mean of clip probabilities
```

Why only the shared passage: reading order and the second text differ between people. The rule "did not read the second text = PD" alone gets 27/37 correct without hearing any voice, so the full recording invites a shortcut.

## Results (person level, leave-one-subject-out, 37 people)

| Features | Accuracy | Sensitivity (PD found) | Specificity (HC correct) | AUC |
|---|---|---|---|---|
| wav2vec 2.0 base (768) | 31/37 = 0.838 | 12/16 = 0.750 | 19/21 = 0.905 | 0.86 |
| Classic acoustic (32) | 27/37 = 0.730 | 11/16 = 0.688 | 16/21 = 0.762 | 0.71 |
| Classic acoustic (17) | 26/37 = 0.703 | 11/16 = 0.688 | 15/21 = 0.714 | 0.71 |
| Shortcut rule (no audio) | 27/37 = 0.730 | 7/16 = 0.438 | 20/21 = 0.952 | 0.70 |
| Always "healthy" | 21/37 = 0.568 | 0/16 | 21/21 | 0.50 |

Four PD speakers (ID16, ID17, ID30, ID34) are missed by all methods. With 37 people, one person = 2.7 percentage points, so differences should be read with care (see the bootstrap in `04_experiments_part1.ipynb`).

## Notebooks (run in Google Colab, in order)

| Notebook | What it does | Output |
|---|---|---|
| `01_passage_clips.ipynb` | Download MDVR-KCL, Whisper transcription, extract the shared passage, cut 5 s clips | `clips_for_jie.zip` (clips + `clips.csv`, `passage_table.csv`) |
| `classic_features_clips.ipynb` (Jie) | Classic acoustic features per clip | `classic_features_17.csv`, `classic_features_32.csv` |
| `02_wav2vec_classifier.ipynb` | wav2vec features, LOSO evaluation, shortcut baseline, classic comparison, final model | `results.csv`, `w2v_logreg.joblib` |
| `03_demo_app.ipynb` | Gradio app: record a reading, get LOW / MEDIUM / HIGH | public demo link |
| `04_experiments_part1.ipynb` | Extra experiments: baselines, bootstrap, error overlap, cut-off and budget, uncertainty, layer sweep, nested LOSO, cost | CSV tables, figures |

`figures/` has hand-drawn explainer diagrams of the experiments.

## Limitations

- 37 speakers, one dataset, one language and accent; results may not transfer.
- The demo assumes the user reads the same passage.
- Demo thresholds (0.35 / 0.65) are for display only.

## Data credit

Jaeger, H., Trivedi, D., & Stadtschnitzer, M. (2019). Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls. Zenodo. https://doi.org/10.5281/zenodo.2867216 (CC BY 4.0)
