# Pink Ribbon

[Open the workspace](https://pink-ribbon-chi.vercel.app/) · [Model notes](https://pink-ribbon-chi.vercel.app/#models) · [Interview guide](INTERVIEW.md)

An educational breast health workspace built around three separate questions. What has changed? What does a report describe? How does an imaging model respond to a crop? A single percentage would hide that these questions use different inputs and labels.

**Research and education only.** No clinical validation, no screening or treatment recommendations. An unusual breast change needs professional evaluation even with a low model score. Use fictional or de-identified data only.

## Demo in 90 seconds

1. Select **Load sample case**, then **Review sample report**. Change the mass margin and run the model again. The log-odds contributions explain the difference.
2. Open **Symptoms**, edit the history and save it. Print the summary or save it as a PDF. The symptom list does not change a report model trained without symptoms.
3. Open **Mammograms** to compare de-identified left and right CC and MLO images. Select **Test pattern**, then **Run CNN** to see a forward pass and class activation map. The pattern is synthetic and has no diagnosis.
4. In **Assistant**, ask “What is BI-RADS?” and open the cited reference. Switch to Hinglish. Optional local generation drafts a question to take to an appointment.
5. Open **Model notes** to see errors as well as aggregate scores.

## Run and verify

From the repository root with Node 20+ and Python 3.11, run

```sh
node tests/check.mjs
python -m http.server 8080 --directory dist
```

Open http://localhost:8080. There is no build step or API key for the default experience. Vercel runs the Node checks and serves only dist. All form and inference state is in tab memory. The first use of PDF.js, Tesseract.js and Transformers.js requires internet access to third-party libraries and weights. Large downloads can fail on constrained devices. Text entry and source retrieval work without them. A refresh discards the case. Downloaded models may stay cached.

## Evidence and boundaries

| Component | Data and task | Evaluation |
|---|---|---|
| Report | [UCI Mammographic Mass](ml/MAMMOGRAPHIC_MASS.md), 831 complete records, L2 logistic regression | 155 held-out profiles/records grouped by identical inputs, ROC-AUC 0.849, sensitivity 84.8%, specificity 73.7% |
| Imaging | 102 Mini-MIAS lesion crops from 98 patient groups, binary research CNN | Five grouped folds, pooled out-of-fold AUC 0.519, sensitivity 60.9%, specificity 41.1%. Near chance. Not a whole-image detector. |
| Interview checklist | Patient-entered symptoms and history | No trained prediction. Notes for a visit. |
| Assistant | Eight bilingual entries with NCI, NHS and UCI references, inverse-frequency weighted retrieval | Source excerpts by default. Optional SmolLM2-360M-Instruct generates a follow-up question from retrieved material. No clinical advice generated. |

The report parser handles English labels such as Age, Mass shape, Margin and Mass density on separate lines. Confirm every extracted field. It does not infer measurements from narrative language. The viewer accepts PNG and JPEG exports, not DICOM. No third-party patient record integration, cloud storage or automatic model fusion.

## Reproduce

```sh
python ml/train_report.py
python -m pip install -r ml/requirements.txt
python ml/prepare_mias.py /path/to/mias-dataset /path/to/Crop_images_Mini_MIAS /path/to/empty-crops
python ml/train_patch.py /path/to/empty-crops
node tests/check.mjs
```

See [pinned data sources](ml/prepare_mias.py) and [fold membership with input hashes](ml/splits.json). Obtain the images independently under their research terms. They are not redistributed. Mini-MIAS is credited to J. Suckling et al., The Mammographic Image Analysis Society Digital Mammogram Database, Exerpta Medica, International Congress Series 1069, 375–378 (1994). Crop mirror category folders contradicted the MIAS metadata. We used IDs and the separate Info.txt labels, retained only single-lesion cases and grouped consecutive film pairs. The split uses seed 41. GPU and library differences can affect refits. No independent external test has been done. The 0.5 threshold is for reporting errors only.

The browser reimplements the four convolution blocks and pooling in JS. The positive-class activation map is the weighted sum of final channels before global pooling, rectified and normalized. It is not a segmentation. Browser resizing can differ from Pillow. The parity test checks the same preprocessed tensor.

The previous Flask code and artifacts remain in repository history and the original folders for comparison. They are excluded from deployment. Do not run the previous clinical scoring or random labeling pipeline. No weights from that model are used here.
