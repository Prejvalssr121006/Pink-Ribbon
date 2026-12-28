# Pink Ribbon in an interview

**My one-minute explanation**

I built a breast health research workspace that distinguishes patient-reported symptoms from the findings a radiologist describes. Patients can record a history and prepare questions for a clinician. The report model takes four structured inputs and exposes the exact contribution of each. I also trained an experimental CNN on labeled mammography crops and tested it by patient. Its performance was close to chance, so it stays in a separate lab. The assistant retrieves cited information in two languages and can generate a follow-up question locally. I prioritized transparent failure handling and reproducibility over a single impressive-looking risk number.

## Why did the design change?

The original model expected microscopic cell measurements. A patient cannot usually supply them. Replacing missing measurements with constants cannot turn that model into a symptom checker. We removed that pathway from production. Age, family history and symptoms are recorded as history. For a mass that is already described by a radiologist, the separate report model uses age, mass shape, margin and mass density. It cannot assess an undiagnosed lump.

## What did you actually train?

- Logistic regression on UCI Mammographic Mass. Of 961 records, 130 lacked required predictors. We standardized age using training data and one-hot encoded three descriptors. The overall BI-RADS assessment was withheld. Identical feature combinations stayed on one side of the split. Patient IDs are unknown. Test errors included 12 false negatives and 20 false positives. ROC-AUC measures ranking, not the chance a particular person has cancer.
- Mini-MIAS CNN. Of 117 mirrored files we kept 102 distinct, single-lesion MLO crops. We corrected reversed directory labels using separate annotations. A first held-out split yielded 0.436 ROC-AUC. A revised 25-epoch training recipe with class weighting was evaluated across five patient-grouped folds, then refit on all crops. Pooled ROC-AUC was 0.519. These are exploratory results, not independent confirmation. Film selection, a small cohort and loss of image detail limit generalization.
- The model reads 64 by 64 grayscale pixels, standardizes each crop and uses 8, 12, 16 and 16 convolution channels. Global average pooling gives one value per channel. The linear head plus sigmoid yields the score. The class activation map uses the same head weights. The heatmap does not prove the highlighted region is disease.

## What is RAG here?

The default assistant is local lexical retrieval over a small hand-written, source-linked knowledge base. Rarer matching terms receive more weight. With the local language model enabled, retrieved passages provide context to SmolLM2 for drafting a question. The primary response remains sourced. Neither patient files nor PHI need to go to a commercial model API. Limitations include incomplete vocabulary, stale content, download size and hallucinations. It is not a fine-tuned medical LLM.

## What would you do with more data?

Obtain pathology-linked paired images with clear usage rights. Match patient, exam, breast side and lesion before pairing CC with MLO. Split by patient before preprocessing. Compare a single-view baseline against a dual-view model. Evaluate on unseen hospitals, inspect calibration and subgroup errors, then involve clinicians in prospective testing. BI-RADS labels alone do not establish biopsy outcomes. Never combine symptom urgency and a lesion score with arbitrary weights.

## Two-view status

I implemented a dual-view EfficientNet-B3 experiment and checked the CC/MLO join on CBIS-DDSM metadata. It produced 616 eligible breast pairs. I smoke-tested the tensor flow, but did not train the paired model because I lacked the matching full-resolution files. The deployed CNN is a separate single-crop model. My four-view viewer does not imply a four-view diagnosis.

