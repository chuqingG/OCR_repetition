# Learning When to Stop in Autoregressive OCR for Visual Information Extraction

When a recognizer reads further, does it recover another line of text or repeat a token it has already produced? This repository compares continuation training with two decoding controls on the same photographs. It measures which annotated words survive, where the transcripts diverge and how much time a few long outputs consume.

## Reproduce the paper tables on CPU

Use Python 3.12 and run the commands from the repository root. The numerical analysis needs only NumPy and the records in [data](data). It runs offline after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --out outputs/paper
python -m unittest -v
```

[reproduce.py](reproduce.py) verifies [input checksums](data/checksums.json), prints all five tables and writes `table1.csv` through `table5.csv` plus `results.json` with unrounded estimates, paired intervals and supplementary analyses. Omit `--out` to print results without creating files. Use a fresh output directory for each run. Keep Python assertions enabled. Three tests of the training objectives require PyTorch and are skipped in the minimal environment.

| Paper result | Evidence included here | Key in `results.json` |
|---|---|---|
| Table 1. Training exposure and TextOCR performance | [Update log](data/updates.csv), [schedule](data/train_plan.json), [per-image counts](data/counts.csv) | `training`, `textocr.table1` |
| Table 2. Changes relative to CE | [Provisional visual judgments](data/reviews.csv) on 737 images and the [review correction](data/study.json) | `textocr.table2`, `textocr.paired_review` |
| Table 3. Shared prefixes, extensions and divergent outputs | [Paired token relations and word counts](data/counts.csv) | `textocr.table3`, `textocr.prefix`, `textocr.coverage` |
| Table 4. TextOCR decoding and A40 latency | [Offset sweeps](data/offsets.csv) and [individual requests](data/latency.csv) | `textocr.table4`, `textocr.costs`, `timing` |
| Table 5. Independent HierText test panel | [Batched outputs](data/hiertext_test.csv), [singleton checks](data/batch_check.csv), [targeted checks](data/targeted.csv) | `heldout` |
| Word overlap and adjacent-line omissions | [Image–word sets summarized by image](data/term_counts.csv), [635 line pairs](data/adjacent_lines.csv) | `overlap`, `adjacent_lines` |
| PaddleOCR-VL-1.5 decoding | [Six primary settings](data/paddle_counts.csv), [exploratory sweep](data/paddle_grid.csv) | `paddle` |
| Split integrity and token probabilities | [Source fingerprints](data/overlap_hashes.csv), [prefix probes](data/probes.csv) | `split_audit`, `textocr.probes` |

### Checks on interpretation

- **Text recovery.** On 912 eligible TextOCR images, mean word coverage increases from 58.52% for UL to 69.85% for Cont. Cutting both transcripts at the shorter content length on each image gives a difference of −0.46 percentage points. Only words completed by the cut count. Across all 1,023 images, at least 251 of 615 changed sequences cannot be obtained by delaying EOS alone.
- **Cost.** On the 128 TextOCR development images held out from offset selection, UL with a 5.75 EOS delay uses 9,088 tokens versus 6,363 for Cont. Three requests account for 45.58 extra seconds on the A40. The other 125 save 3.93 seconds in total. The repetition penalty removes the three length-limit events, while 89 image–word pairs occur only with Cont and 21 only with the penalized decoder.
- **Transfer.** On HierText, Cont covers 64.31% of eligible words per image and UL with a 5.75 delay covers 58.45%. On 29 images, Cont recovers every eligible word in at least one adjacent-line pair where the penalized decoder recovers none. The reverse occurs on zero images. These are annotation-based comparisons.
- **Limits of the evidence.** The primary filter retains distinct alphanumeric words of at least four characters containing a letter after NFKC normalization and case folding. Images without eligible words still count toward cost. Costs include terminal EOS. A length cap, periodic suffix or unmatched word alone cannot establish hallucination. The visual review has unresolved cases and cannot estimate population hallucination rates.

## What is needed for each level of reproduction?

| Task | Additional inputs |
|---|---|
| Recompute the tables, intervals and split comparison | None |
| Redraw Figs. 2–4 | [Plotting dependencies](requirements-figures.txt) |
| Redraw all five EPS figures | Plotting dependencies and four original TextOCR JPEGs |
| Verify reference counts or rebuild source fingerprints | Official annotations or unpacked source images, respectively |
| Run the released GLM-OCR examples or the Paddle experiment | The corresponding public model, images and model environment |
| Rebuild the training inputs | GLM-OCR processor and tokenizer, plus the training images |
| Fit the three GLM-OCR arms | GLM-OCR backbone, training inputs and the **Start** adapter |
| Rerun adapted GLM-OCR inference | GLM-OCR backbone and the adapters identified below |

**Scope of this release.** The repository includes numerical records, the supervised token positions, crop coordinates, training schedule and executable experiment code. Source photographs, full prediction archives, model weights and study adapters are external. The public backbone alone cannot recreate the original Start state. The numerical results above can be checked independently of those files. Repeating the visual judgments would require a new review of the images and transcripts.

## Inputs and environment for optional runs

Use the original files under their providers' terms. Only prepare the inputs for the experiment you want to run.

- [TextOCR v0.1](https://textvqa.org/textocr/dataset/) supplies the train and validation JSON files and JPEGs from `train_images`. Place the JPEGs directly in `inputs/images/textocr-v01/`.
- [HierText](https://github.com/google-research-datasets/hiertext/tree/70b6620b2b112597d8219e11eee9773a1403827c) supplies `gt/test.jsonl.gz` and the images. Use `inputs/images/hiertext/{train,validation,test}/<image_id>.jpg` for the respective splits.
- [COCO 2014 train](https://cocodataset.org/#download) supplies `inputs/images/cocotext2014/COCO_train2014_000000095100.jpg` for the COCO-Text training example. Recomputing all overlap fingerprints requires the 512 COCO images listed in [the audit](data/overlap_hashes.csv).
- Use the pinned [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628) and [PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5/tree/c58f4eb0888f3eef2be7a5e9b093476b27f4af51) snapshots in the directories below. Model loading uses local files.

The commands below share these shell variables. Place both official TextOCR JSON files under `inputs/annotations/` for the full ID check.

```sh
I=inputs/images
V=inputs/annotations/TextOCR_0.1_val.json
H=inputs/annotations/test.jsonl.gz
G=inputs/glm-ocr
P=inputs/paddle-ocr-vl-1.5
A=inputs/adapters
```

### Verify image selection and annotations

```sh
python prepare.py --annotations "$V" --check-annotations
python check_split.py --hiertext "$H" --textocr inputs/annotations
python train.py plan
```

The first command reconstructs the TextOCR panel using [fixed exclusions](data/exclusions.csv) and checks four reference filters. The second reconstructs the 1,000-image HierText panel, checks word and line counts, compares all TextOCR train and validation IDs and tests the archived fingerprints against 33,312 source records. Add `--images "$I"` to rebuild every fingerprint from the original pixels. This optional step needs all listed images, including HierText validation, and Pillow. The final command checks the TRAIN schedule and masks without loading a model.

### Draw the figures

```sh
python -m pip install -r requirements-figures.txt
python figures.py --out outputs/plots
python figures.py --images "$I/textocr-v01" --out outputs/all-figures
```

The first figure command renders Figs. 2–4. The second adds Figs. 1 and 5 using `1057acabfa704a35.jpg`, `494f750973f9863e.jpg`, `fbac42c3a2ee2a21.jpg` and `03486477f41d883f.jpg`. These illustrations show the study examples and fixed excerpts. The script uses Times New Roman where available and warns when it substitutes DejaVu Serif.

### Model environment

```sh
python -m pip install -r requirements-model.txt
export CUDA_VISIBLE_DEVICES=0
```

The study used Python 3.12.12, PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 12.4. Use matching CUDA builds. The training, probe, timing and cross-model scripts use one CUDA device. Save each experiment in its own directory. Native runs store the input tensors, model and code identifiers, generation settings, output token IDs, decoded text and stop reasons. Allow space for these files.

## Experiments using public checkpoints

### GLM-OCR examples in Fig. 1

```sh
python generate.py --arm base --model "$G" --images "$I/textocr-v01" --out outputs/fig1
```

This runs the released recognizer on TextOCR ranks 197 and 9. The digit loop in the figure note is a separate observation from UL with a 5.75 delay. The two public example runs do not enter the aggregate tables.

### PaddleOCR-VL-1.5 on the same 128 TextOCR images

```sh
python paddle_inference.py --model "$P" --images "$I/textocr-v01" --output outputs/paddle
python paddle_collect.py --predictions outputs/paddle --model "$P" \
  --annotations "$V" --destination outputs/paddle-scored
python paddle_summary.py --data outputs/paddle-scored
```

[paddle_inference.py](paddle_inference.py) uses Paddle's own processor with the full image followed by `OCR:`. It subtracts 0, 4.75 or 5.75 from the single EOS logit with and without a 1.10 repetition penalty (RP). The study uses greedy decoding with `use_cache=False` and direct checks of replayed outputs. The larger sweep is exploratory. The comparison concerns changes within Paddle because the two recognizers use different tokenizers and logit scales. For a smoke test, add `--limit 1` to inference and choose a separate directory. Scoring requires all 128 images.

## GLM-OCR training and evaluation

### Training from the study initialization

**Start** identifies the adapter at the beginning of the controlled comparison. Save it as `$A/start.safetensors`. [study.json](data/study.json) gives the expected SHA-256 values of the backbone, tokenizer and study adapters. [train.py](train.py) verifies each of the 4,903 reconstructed views against its recorded tensor hash.

```sh
python train.py check --model "$G" --images "$I"
for arm in ce ul cont; do
  python train.py "$arm" --model "$G" --images "$I" \
    --start "$A/start.safetensors" --out outputs/trained
done
```

Each arm starts independently and attempts 260 updates on rank-8 query and value adapters. Each step uses 20 masked cross-entropy examples (CE) and three guard anchors. UL adds unlikelihood at one unsupported next token. Cont also supervises two prefixes with verified visible continuations. The schedule contains 5,200 CE exposures, 260 negative exposures for UL and Cont, and 520 continuation exposures for Cont. [interventions.py](interventions.py) implements the losses, optimizer and update safeguard. Use `--steps 1` in a different output directory for a training smoke test.

### TextOCR predictions, EOS sweeps and training probes

The commands below assume the original `start.safetensors`, `ce.safetensors`, `ul.safetensors` and `cont.safetensors` in `$A`. For newly fitted arms, keep the original Start command, set `A=outputs/trained` before the loop and add `--new-adapter` inside the loop. Add `--new-adapters` to the probe and subsequent `glm_runs.py` commands. These options record the new hashes.

```sh
python generate.py --arm start --adapter "$A/start.safetensors" \
  --model "$G" --images "$I/textocr-v01" --out outputs/native
for arm in ce ul cont; do
  python generate.py --arm "$arm" --adapter "$A/$arm.safetensors" \
    --model "$G" --images "$I/textocr-v01" --out outputs/native
done
python probe.py --model "$G" --images "$I" --adapters "$A" --out outputs/probes
python prepare.py --annotations "$V" --tokenizer "$G/tokenizer.json" \
  --start outputs/native/start.jsonl --ce outputs/native/ce.jsonl \
  --ul outputs/native/ul.jsonl --cont outputs/native/cont.jsonl \
  --calibration outputs/native/calibration.jsonl \
  --transfer outputs/native/transfer.jsonl --penalty outputs/native/penalty.jsonl \
  --probes outputs/probes/ce.jsonl outputs/probes/ul.jsonl outputs/probes/cont.jsonl \
  --out outputs/text-scored
python analyze.py --data outputs/text-scored --json
```

The probe is optional. Omit its command and the `--probes` line if only evaluating images. It measures target and combined EOS log probabilities at 90 negative and 21 visible training prefixes. Fresh predictions receive no archived visual grades or optimizer statistics.

[generate.py](generate.py) passes each full image before `Text Recognition:`. The UL run includes a 25-offset sweep on 64 calibration images and six settings on 128 disjoint transfer images. Both sets come from development data. The transfer analysis keeps the study offsets fixed at 4.75 and 5.75. [decoding.py](decoding.py) lowers both EOS logits. With a fixed penalty the best content token stays unchanged, so smaller offsets can be recovered from a longer greedy trajectory. Changing the penalty requires a new trajectory. Use `--rank 9` with a separate output directory for a single transfer case.

### Inspect the paired visual review

```sh
python review.py --images "$I/textocr-v01" --ce outputs/native/ce.jsonl \
  --ul outputs/native/ul.jsonl --cont outputs/native/cont.jsonl --out outputs/review.html
```

Open the local HTML file alongside the original photographs. The review covers all 690 images where either output changed relative to CE and 47 unchanged controls. The remaining 286 images had identical outputs. [review.py](review.py) checks the source JPEG, input tensor, token sequences, transcripts and stopping reasons against the [archived identities](data/review_keys.csv). It hides the archived judgments whenever the predictions differ.

Each comparison has six independent fields. `repair` and `new` concern removal or introduction of unsupported text. `recover` and `loss` concern distinct visible text. `repeat_loss` concerns genuine repetitions and `early` marks omissions due to premature stopping. The model-assisted grades distinguish high and medium confidence, unresolved evidence, no finding and identical output. Keep unresolved cases separate. Identical outputs can share an error.

### A40 latency, HierText transfer and adjacent lines

```sh
python glm_runs.py latency --model "$G" --adapters "$A" \
  --images "$I/textocr-v01" --out outputs/latency
python glm_runs.py hiertext --model "$G" --adapters "$A" \
  --images "$I/hiertext/test" --out outputs/hiertext
python glm_runs.py targeted --model "$G" --adapters "$A" \
  --images "$I/hiertext/test" --out outputs/targeted
python score_glm.py --tokenizer "$G/tokenizer.json" \
  --timing outputs/latency --annotations-text "$V" \
  --hiertext outputs/hiertext --annotations-hier "$H" \
  --targeted outputs/targeted --out outputs/scored
python supplement.py --data outputs/scored --part both
python reproduce.py --paired-data outputs/scored
```

- **Latency.** [glm_runs.py](glm_runs.py) executes direct calls with CUDA synchronization. Wall time starts with cached JPEG bytes and ends with decoded text. It includes preprocessing and device transfer, excluding disk reads and model loading. After 16 warm-ups, 128 images × 8 settings give 1,024 primary requests. Another 48 requests repeat the three original extreme cases. Only the primary requests enter panel estimates. Absolute times depend on hardware and load.
- **HierText.** The eight settings run on 1,000 test images, of which 995 have eligible words. Keep the specified batches of 16 sorted by prompt length. Floating-point differences can change greedy trajectories with different batch compositions. The first 16 images also run individually. The optional `targeted` command checks seven selected images under three settings separately from the main comparison.
- **Scoring.** For timing alone, pass only `--timing` and `--annotations-text` alongside the tokenizer and output path, then use `--part timing`. For HierText alone, use `--hiertext` and `--annotations-hier` with `--part heldout`. Smoke runs with `--limit` are excluded from full scoring.
- **Adjacent lines.** [adjacent_lines.py](adjacent_lines.py) checks the included pairs independently. Each line must have at least two qualifying words unique to the image and at least 20 input pixels high. [score_glm.py](score_glm.py) rebuilds these pairs and the per-image term overlaps from new predictions. A missing pair measures absence of the selected words anywhere in the transcript, independent of reading order.
