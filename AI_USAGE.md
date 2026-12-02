# AI Usage Log - Group RTX5090 - CO3133, Semester-261

## Course Website Setup

### Entry CW-1

- **Tool:** ChatGPT
- **Used by:** Dang Thanh Phu
- **Task:** Week 3 — Setting up the course website (HTML/CSS, navigation links, GitHub Pages, disclosure wording)
- **Prompt summary:** Asked to create a simple CO3133 website for Group RTX5090 with a homepage and three assignment report pages, preserving existing repository content.
- **AI contribution:** Suggested HTML/CSS page structure, navigation links, GitHub Pages setup steps, and disclosure wording.
- **Student verification:** Adjusted group details, repository URLs, and page paths; checked all local links in the browser. Cross-checked with the course handbook, repository files, and official GitHub Pages documentation.
- **Affected files/sections:** `index.html`; `assignment1.html`; `assignment2.html`; `assignment3.html`; `AI_USAGE.md`
- **Responsible member:** Dang Thanh Phu

---

## Assignment 1

### Entry A1-1

- **Tool:** ChatGPT (OpenAI, GPT-5.6 Sol)
- **Used by:** Dang Thanh Phu
- **Task:** A1 M1 — Data preparation, EDA, and training pipeline
- **Prompt summary:** Asked about DataLoader function prototypes, required libraries and syntax, using `argparse` in `train.py`, saving per-epoch training/validation results (loss, accuracy, macro-F1) to CSV, explaining/fixing PyTorch function syntax, and an example of plotting.
- **AI contribution:** Explained function prototypes, library usage, and syntax; gave examples for the CLI argument parser, CSV logging, and plotting.
- **Student verification:** Read and understood the explanations before use; wrote and adapted the code personally. Tested locally by checking dataset sizes, preprocessing output, EDA figures, training execution, checkpoints, and saved CSV files. Compared with PyTorch documentation.
- **Affected files/sections:** `src/train.py` (direct); `src/data.py`, `src/eda.py` (indirect)
- **Responsible member:** Dang Thanh Phu

### Entry A1-2

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A1 M1 — Plotting results from CSV
- **Prompt summary:** Asked how to use matplotlib to plot loss, F1 score, and accuracy from `linear_history.csv` and `mlp_history.csv` to compare the Linear and MLP models. Log: https://share.gemini.google/bx1k8Hgs9Epo
- **AI contribution:** Taught matplotlib usage and syntax with example plotting code.
- **Student verification:** Wrote the code, studied each function, and updated parameters and paths to match the assignment. Ran the script and checked that `training_curves.png` showed the expected graph.
- **Affected files/sections:** `src/plot_curves.py`
- **Responsible member:** Cao Duc Thanh

### Entry A1-3

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A1 M1 — Editing `assignment1.html` for the M1 draft
- **Prompt summary:** Asked how to edit and add details to the HTML page of the A1 M1 draft (no prior HTML experience). Log: https://share.gemini.google/TgX9DyJ9Nqcz
- **AI contribution:** Explained how to edit the HTML page.
- **Student verification:** Edited the file to match the assignment and checked the deployed page at https://phsuuuuuu.github.io/CO3133_sem261_groupRTX5090/assignment1/assignment1.html
- **Affected files/sections:** `docs/assignment1/assignment1.html`
- **Responsible member:** Cao Duc Thanh

### Entry A1-4

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A1 M2 — Fixing LSTM errors
- **Prompt summary:** Asked to explain and fix runtime errors in an LSTM implemented following the D2L book. Log: https://share.gemini.google/wVjtB3LHu1b6
- **AI contribution:** Explained the errors and suggested fixes for the PyTorch code.
- **Student verification:** Followed the explanations, fixed the errors, and discussed alternatives with the AI. Ran the code successfully and confirmed accuracy reached ~90% in `results/figures/training_curves.png`.
- **Affected files/sections:** `src/models/lstm.py`
- **Responsible member:** Cao Duc Thanh

### Entry A1-5

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A1 M2 — Implementing the Transformer
- **Prompt summary:** Asked how to implement the Transformer architecture in code. Log: https://share.gemini.google/X2LdCo2AsJpd
- **AI contribution:** Explained how to implement the Transformer and discussed design options for the model.
- **Student verification:** Implemented the model following the AI's explanation and the D2L book. Ran the code successfully and confirmed accuracy reached ~80% with ViT in `results/figures/training_curves.png`.
- **Affected files/sections:** `src/models/transformer.py`
- **Responsible member:** Cao Duc Thanh

### Entry A1-6

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A1 M2 — Writing the report
- **Prompt summary:** Asked to help organize ideas, suggest content covering the handbook requirements, and check the report. Log: https://share.gemini.google/phX1ifjJFugp
- **AI contribution:** Organized ideas, suggested content, and reviewed the draft.
- **Student verification:** Wrote the report based on the suggestions, then checked it against the Assignment 1 files.
- **Affected files/sections:** Assignment 1 Report
- **Responsible member:** Cao Duc Thanh

### Entry A1-7

- **Tool:** GPT-6
- **Used by:** Dang Thanh Phu
- **Task:** A1 M2 — Writing the report
- **Prompt summary:**
  - *LSTM architecture and parameters:* How the LSTM processes Fashion-MNIST images as 28 rows of 28 features; the parameter-count formula for hidden dimension 2,048; why PyTorch has separate input-to-hidden and hidden-to-hidden biases.
  - *Transformer architecture:* Splitting 28 × 28 images into 49 patches, 32-dim embeddings, classification token, positional embeddings, Q/K/V projections, four attention heads, residual connections, feed-forward layers, tensor dimensions, and the 28,202 trainable parameters.
  - *Training behavior and checkpoint selection:* Interpreting training/validation curves, overfitting/underfitting, and why the best validation macro-F1 checkpoint may differ from the lowest validation loss epoch.
  - *Results and limitations:* Interpreting accuracy, macro-F1, training/inference time, and parameter counts of the five architectures; the Transformer improvement from 10 to 30 epochs; limitations of comparing models under unequal parameter and compute budgets.
- **AI contribution:** Explained LSTM/Transformer concepts, PyTorch LSTM biases, data normalization, training procedures, and evaluation metrics; helped structure and refine technical explanations in the report.
- **Student verification:** Wrote the report from the explanations, then compared all statements with the recorded experimental results and Assignment 1 files to make sure the data was correct.
- **Affected files/sections:** Report Sec. 2.1, 2.5–2.8, 3.1–3.2, 3.6
- **Responsible member:** Dang Thanh Phu

### Entry A1-8

- **Tool:** GPT-6
- **Used by:** Dang Thanh Phu
- **Task:** A1 M2 — Website organization and report integration
- **Prompt summary:** Asked to restructure the Assignment 1 and Assignment 3 folders/pages following Assignment 2's format, add the A1 M2 report to the website, and leave a placeholder for the YouTube presentation link.
- **AI contribution:** Reorganized the pages using Assignment 2's layout, integrated the M2 report viewer, and added presentation link placeholders.
- **Student verification:** Used the existing Assignment 2 page as the layout reference; kept A1 draft content in a separate M2 page and linked the M2 viewer to the existing report PDF. Checked local link destinations, milestone cards, page titles, placeholders, and formatting against files in `docs/assignment1`, `docs/assignment2`, `docs/assignment3`, and `docs/reports/Assignment1_M3_RTX5090.pdf`.
- **Affected files/sections:** Assignment 1 and Assignment 3 landing pages; A1 M2 draft page; A1 M3 report viewer
- **Responsible member:** Dang Thanh Phu

### Entry A1-9

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Cao Duc Thanh
- **Task:** A1 M2 / A2 M2 — Final check before submission (28 Oct 2026)
- **Prompt summary:** Asked to check A1 M2 and A2 M2 against `handbook-ene.pdf`, then fix the missing items.
- **AI contribution:** Found inconsistent CNN numbers in the A1 report (93.19% vs 93.08%) and fixed them using `results/cnn/cnn_ep10_history.csv`. Rewrote the A1 report AI disclosure and references, rewrote `assignment1/README.md`, added the slides/checkpoint links, filled the A2 M2 draft discussion sections from `metrics_val.json`, and fixed page/README inconsistencies.
- **Student verification:** Re-checked every changed number against the CSV/JSON logs, recompiled the report, and opened the updated pages.
- **Affected files/sections:** A1 report Sec. 3.2, 3.4, 4, References; `assignment1/README.md`; `docs/index.html`; `docs/assignment1/*`; `docs/assignment2/*`; `assignment2/README.md`
- **Responsible member:** Cao Duc Thanh

---

## Assignment 2
### Entry A2-0

- **Tool:** GPT and Claude  sonet5.5
- **Used by:** Dang Thanh Phu
- **Task:** A2 M1 — Finding a model 
- **Prompt summary:** asked to explain the deeplabv3 - resnet50
- https://claude.ai/share/e811ee5a-03e9-4770-a434-d7b4ba05a441
- https://chatgpt.com/share/6af400a0-25cc-83ec-b0b6-66ff7d3df1b5
- **AI contribution:** Explained modelss
- **Student verification:** Checked the explanation against the PyTorch (torchvision) documentation for deeplabv3_resnet50.
- **Affected files/sections:** Assignment 2 model selection
- **Responsible member:** Dang Thanh Phu
- 
### Entry A2-1

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M1 — Understanding the requirements and finding a dataset
- **Prompt summary:** Asked to explain the Assignment 2 specification and suggest suitable datasets. Log: https://gemini.google.com/app/6c45defefd0a4e2a
- **AI contribution:** Explained the specification and suggested candidate datasets.
- **Student verification:** Looked up each suggested dataset online:
  - https://www.kaggle.com/datasets/bardiaardakanian/voc0712
  - https://www.kaggle.com/datasets/sovitrath/voc-2012-segmentation-data
  - https://www.cityscapes-dataset.com/
  - https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset
  - https://www.kaggle.com/datasets/pengcw1/market-1501
  - https://www.kaggle.com/datasets/whurobin/dukemtmcreid
  - https://www.kaggle.com/datasets/abhyudaya12/veri-vehicle-re-identification-dataset
- **Affected files/sections:** Assignment 2 dataset selection
- **Responsible member:** Cao Duc Thanh

### Entry A2-2

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M1 — Research and proposal writing
- **Prompt summary:** Asked about the datasets, pretrained and from-scratch models, the training process, how to write a proposal, and whether the proposal met the specification. Log: https://share.gemini.google/DGWCyHXayaPi
- **AI contribution:** Provided background on datasets, models, and training; gave proposal-writing guidance and reviewed the proposal against the specification.
- **Student verification:** Checked the information against:
  - https://arxiv.org/pdf/2105.15203
  - https://www.cityscapes-dataset.com/
  - https://pyimagesearch.com/2016/11/07/intersection-over-union-iou-for-object-detection/
  - https://www.geeksforgeeks.org/machine-learning/u-net-architecture-explained/
  - https://wiki.cloudfactory.com/docs/mp-wiki/model-architectures/deeplabv3
- **Affected files/sections:** Assignment 2 Proposal
- **Responsible member:** Cao Duc Thanh

### Entry A2-3

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M2 — How to implement the data.py
- **Prompt summary:** Asked about how to implement src/data.py and explain what the file did
- **AI contribution:** Give the sample code and explain what each line of code means and how it connects to the problem
- **Student verification:** implemnt the code and try to understand every line of code, run it with the model U-net
- **Affected files/sections:** `assignment2/src/data.py`
- **Responsible member:** Cao Duc Thanh

### Entry A2-4

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M2 — Debugging a DeepLabV3 batch-size crash and optimizing the DataLoader
- **Prompt summary:** Asked to fix `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 256, 1, 1])` in DeepLabV3 training on Cityscapes.
- **AI contribution:** Explained why single-sample batches break BatchNorm in ASPPPooling; suggested `drop_last=True` and a batch-size safeguard.
- **Student verification:** Read the PyTorch `nn.BatchNorm2d` docs and the torchvision DeepLabV3 implementation; confirmed 2,481 training samples with batch size 8 leave a final batch of 1. Set `drop_last=True` in `src/data.py`, added a single-sample batch skip in `src/train.py`, and ran the full 10 epochs on an RTX 5070 Ti without errors.
- **Affected files/sections:** `assignment2/src/data.py`; `assignment2/src/train.py`; `assignment2/configs/deeplabv3.yaml`
- **Responsible member:** Cao Duc Thanh

### Entry A2-5

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M2 — Learn and implement the U-net
- **Prompt summary:** Ask about how U-net works and how each layer contributes to the whole model, and how to implement U-net using pytorch
- **AI contribution:** Give the explaination of U-net and produce the sample code for U-net
- **Student verification:** Learn and try to understand the model. Then implement the U-net and compare the code with the theory.
- **Affected files/sections:** `src/models/unet.py`
- **Responsible member:** Cao Duc Thanh

### Entry A2-6

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M2 — Preliminary metrics comparison and M2 draft webpage scaffolding
- **Prompt summary:** Asked to give knowledge about loss used in segmatation problem and how to implement losses.py, give code to test the files
- **AI contribution:** Give the theory of loss function used in segmantation problem, instruct student to write code line by line and then write code for testing 
- **Student verification:** losses.py runs well with the test file
- **Affected files/sections:** losses.py, class_weights.json, test_losses.py
- **Responsible member:** Cao Duc Thanh

### Entry A2-7

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — Write weightedCELoss, SoftDiceLoss
- **Prompt summary:** Asked to plot comparative training curves (Loss, mIoU, Dice) from the U-Net and DeepLabV3 `log.csv` files, and to format the M2 draft webpage with EDA findings, model architectures, and preliminary result tables.
- **AI contribution:** Produced plotting code for the comparison curves and scaffolded the M2 draft page following Handbook Sec. 7.5 and Sec. 22.
- **Student verification:** Confirmed all numbers (U-Net best mIoU 31.34%, DeepLabV3 best mIoU 56.57%) against `assignment2/checkpoints/unet_base_1024x512_s42/log.csv` and `assignment2/checkpoints/deeplabv3/exp_1/log.csv`; checked against `handbook-ene.pdf` Sec. 7.5. Verified image paths, responsive layout, and navigation on GitHub Pages.
- **Affected files/sections:** `docs/assignment2/m2.html`; `docs/assignment2/assignment2.html`; `docs/figures/a2_training_curves.png`; `assignment2/README.md`
- **Responsible member:** Cao Duc Thanh


### Entry A2-8

- **Tool:** Claude (Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A2 — Migrating training from local to colab by using single-file Google Colab training notebook (colab.ipynb)
- **Prompt summary:** Asked to write a Colab notebook based on the code in src/, in one .ipynb file. It had to ask whether to resume training from Google Drive after the dataset is prepared, ask at the end whether to download or save the checkpoints and logs to Google Drive.
- **AI contribution:** Wrote colab.ipynb as a new file based on src/, without changing any other file. Merged the code from src/ (common, cost, transforms, data, metrics, models, evaluate, train) and from scripts/prepare_data.py and scripts/create_splits.py into the notebook, so it no longer needs git clone or the YAML configs. Added a question after data preparation that mounts Google Drive from a folder link or path and copies last.pt, best.pt, log.csv and metrics_test.json for each model to resume training. Added a question at the end that downloads the results as a zip and/or copies them to Google Drive, overwriting older files. Changed resume so that EPOCHS is the total number of epochs instead of extra epochs. Also applied the EVAL_EVERY setting, made checkpoint saving atomic, saved the AMP scaler state, and added checkboxes to choose which models to train. Ran the train, resume and evaluate code locally on a small fake dataset; the Drive, download and dataset-download steps could not be tested outside Colab.
- **Student verification:** ran colab.ipynb on Colab end to end, tested the resume question with a Drive folder link, confirmed training continued from the saved epoch, and checked that the export step saved the files to Drive and downloaded the zip.
- **Affected files/sections:** `colab.ipynb` (new file)
- **Responsible member:** Dang Thanh Phu

### Entry A2-9

- **Tool:** Claude (Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A2 M3 — Integrate result scores into the report tables
- **Prompt summary:** Asked to fill in the results tables with the scores from the training logs and test files.
- **AI contribution:** Only integrated the result scores: read the best-epoch validation metrics from each run's log.csv and the test metrics from each metrics_test.json, and filled them into the LaTeX results tables (mIoU, Dice, pixel accuracy, loss, epoch, training time). Checked that every number matches its source file and noted that the test metrics for the WCE and CE+Dice runs could not be verified because their metrics_test.json files are missing.
- **Student verification:** manually compared each table value with the log.csv and metrics_test.json files in each directory of models.
- **Affected files/sections:** Report Section 3.2 (Quantitative Results tables)
- **Responsible member:** Dang Thanh Phu

### Entry A2-10

- **Tool:** Claude (Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A2 M3 — Demo: evaluate the partial fine-tuned DeepLabV3 (layer3 + layer4 + head)
- **Prompt summary:** Asked to run the evaluation for the partial fine-tuning model and to provide the command used for the live demo.
- **AI contribution:** Located the config and best checkpoint, ran src.evaluate on the full test split (500 images), saved the metrics to JSON, printed the per-class IoU, and checked that partial_resnet50_deeplabv3.py freezes the backbone and unfreezes only layer3 and layer4. Gave the evaluation and per-class IoU commands for the demo.
- **Student verification:** Re-ran the command on an RTX 4050 Laptop GPU and got the same result: best checkpoint from epoch 59, mIoU 66.53%, mean Dice 78.48%, pixel accuracy 94.07%. These match the existing checkpoints/deeplabv3/resnet_layer3_4_finetune/metrics_test.json. Read the freezing code in src/models/partial_resnet50_deeplabv3.py to confirm that layer1 and layer2 stay frozen.
- **Affected files/sections:** `assignment2/demo/*`
- **Responsible member:** Dang Thanh Phu

### Entry A2-11

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — Write visualization of the training results
- **Prompt summary:** Asked to create visualize.py implementing comparison, curate 4 distinct groups
- **AI contribution:** Provided the visualization script structure with cityscapes mapping, error map generation logic, matplotlib plotting
- **Student verification:** Ran visualize.py on local, checked 4 figures, inspected color consistency against official Cityscapes labels
- **Affected files/sections:** `assignment2/src/visualize.py`; `a2_qual_*.png`
- **Responsible member:** Cao Duc Thanh

### Entry A2-12

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — Error analysis
- **Prompt summary:** Asked to create error_analysis.py implementing confusion matrix, boundary error density, scale-dependent recall curate 4 distinct groups, and a quantitative error taxonomy table
- **AI contribution:** Provided the evaluation script, boundary extraction, and confusion matrix heatmap plotting
- **Student verification:** Ran error_analysis.py on local, verified metrics, and checked the generated plots
- **Affected files/sections:** assignment2/src/error_analysis.py; a2_confusion_matrix.png; a2_boundary_error.png
- **Responsible member:** Cao Duc Thanh

### Entry A2-13

- **Tool:** Claude Opus 5.5
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — scripts for report data extraction and benchmarking
- **Prompt summary:** Asked to write utility scripts (m3_training_summary.py, m3_error_qual.py, m3_eda_stats.py, benchmark_cost.py) to extract EDA statistics, summarize training runs, analyze error taxonomy, and benchmark model compute costs for the report
- **AI contribution:** Provided the script logic for parsing logs, computing error categories, calculating dataset statistics, measuring FLOPs/latency, and exporting output JSONs and summary figures
- **Student verification:** Ran all scripts locally on GPU, verified that output JSON files and plots matched the raw logs and dataset, and cross-checked numbers before including them in the report
- **Affected files/sections:** assignment2/scripts/m3_training_summary.py, m3_error_qual.py, m3_eda_stats.py, benchmark_cost.py, docs/figures/m3/*; Report Sections 2.1, 3.2, 3.3, 3.5
- **Responsible member:** Cao Duc Thanh

### Entry A2-14

- **Tool:** Gemini 3.8 Flash
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — Writing report
- **Prompt summary:** Asked to help organize ideas, suggest content covering the handbook requirements, and check the report.
- **AI contribution:** Organized ideas, suggested content, and reviewed the draft.
- **Student verification:** Wrote the report based on the suggestions, then checked it against the Assignment 2 files.
- **Affected files/sections:** Assignment 2 Report
- **Responsible member:** Cao Duc Thanh

### Entry A2-15

- **Tool:** Claude (Claude Opus 5.5)
- **Used by:** Cao Duc Thanh
- **Task:** A2 M3 — Creating slides
- **Prompt summary:** Asked to create slides based on our work for the video presentation.
- **AI contribution:** Provided the pdf slide for our presentation.
- **Student verification:** Read the slides and checked the details of slide.
- **Affected files/sections:** Video and slide of assignment
- **Responsible member:** Cao Duc Thanh

---





## Assignment 3

### Entry A3-1

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M1 — Understanding the requirements and finding a dataset
- **Prompt summary:** Asked to explain the assignment 3 specification and suggest suitable datasets (especially for autonomous).
- **AI contribution:** Explained the specification and suggested candidate datasets.
- **Student verification:** Looked up suggested dataset online: https://www.cvlibs.net/datasets/kitti/index.php and https://www.kaggle.com/datasets/seaninggg/crisismmd-multimodal-crisis-dataset
- **Affected files/sections:** Assignment 3 dataset selection
- **Responsible member:** Cao Duc Thanh

### Entry A3-2

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M1 — Checking the proposal of assignment 3
- **Prompt summary:** Asked to check the proposal if it meets the requirement of handbook.
- **AI contribution:** Check and report to me.
- **Student verification:** Read the AI report and fix the errors
- **Affected files/sections:** Assignment 3 proposal
- **Responsible member:** Cao Duc Thanh

### Entry A3-3

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M2 — Set up the structure for assignment 3
- **Prompt summary:** Asked to do the colab_setup.ipynb, requirements.txt and base.yaml
- **AI contribution:** Generate those files in assignment 3
- **Student verification:** Read AI files and run it successfully
- **Affected files/sections:** requirements.txt, colab_setup.ipynb, base.yaml
- **Responsible member:** Cao Duc Thanh

### Entry A3-4

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M2 — Write encoder for 4 models and write lidar model
- **Prompt summary:** Asked to instruct me how to write the encoder.py and m2_lidar.py in a way that I must write myself, and then explain the whole file for me 
- **AI contribution:** instruct me how to write those files
- **Student verification:** Read the instruction and try to write those files myself
- **Affected files/sections:** m2_lidar.py, encoder.py
- **Responsible member:** Cao Duc Thanh

### Entry A3-5

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M2 — Write evaluation.py
- **Prompt summary:** Asked to instruct me how to write the evaluation.py in a way that I must write myself, and then explain the whole file for me 
- **AI contribution:** instruct me how to write those files
- **Student verification:** Read the instruction and try to write those files myself
- **Affected files/sections:** evaluate.py
- **Responsible member:** Cao Duc Thanh

### Entry A3-6

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M2 — Write m4_conf.py
- **Prompt summary:** Asked to instruct me how to write the m4_conf.py in a way that I must write myself, and then explain the whole file for me 
- **AI contribution:** instruct me how to write those files
- **Student verification:** Read the instruction and try to write those files myself
- **Affected files/sections:** m4_conf.py
- **Responsible member:** Cao Duc Thanh

### Entry A3-7

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M2 — Final M2 audit against handbook, README, and updating A3 M2 / proposal pages
- **Prompt summary:** Asked to check A3 M2 completion against handbook-ene, create a concise README.md, update Proposal status to Approved, and reformat A3 M2 page to match A2 M2 style.
- **AI contribution:** Audited repository files against requirements, drafted README.md, and updated assignment3.html and m2.html.
- **Student verification:** Cross-checked assignment3/README.md, assignment3.html, and m2.html against handbook-ene, logged metrics, and A2 M2 page.
- **Affected files/sections:** index.html, assignment3.html, m2.html, README.md
- **Responsible member:** Cao Duc Thanh

### Entry A3-8

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M2 — Integrating the src/ .py modules into the Colab training notebook
- **Prompt summary:** Asked to integrate the project .py files into the training Colab notebook so it runs in the Colab environment.
- **AI contribution:** Merged the encoder, decoder, M1 RGB-only and M3 early fusion models, data/transform, loss/metric and training builders from src/ into self-contained cells in training.ipynb, adapted for Colab.
- **Student verification:** Ran training.ipynb on Colab (A100) to train M1 and M3 and compared the notebook code against the original src/ files.
- **Affected files/sections:** src/colab/training.ipynb (from encoder.py, decoder.py, m1_rgb.py, m3_early.py, data_and_transform.py, loss_and_metric.py, train.py)
- **Responsible member:** Dang Thanh Phu

### Entry A3-9

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M2 — Dataset split and GT depth distribution tables for EDA
- **Prompt summary:** Asked to compute the per-split statistics and GT depth distribution of the dataset.
- **AI contribution:** Wrote the EDA cells that count pairs, valid GT pixels and GT density per split, and the share of GT pixels in the 0–20, 20–40, 40–80 and > 80 m ranges, saved as CSV tables.
- **Student verification:** Ran eda.ipynb and checked the pair counts against the split file lists and the training logs.
- **Affected files/sections:** src/colab/eda.ipynb, results/distribution/table1_splits.csv, results/distribution/table2_gt_depth.csv
- **Responsible member:** Dang Thanh Phu

### Entry A3-10

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M2 — Building and updating the A3 M2 HTML page
- **Prompt summary:** Asked to create the A3 M2 draft page, add a dataset split / GT depth table.
- **AI contribution:** Drafted m2.html, added the split / GT depth table from the EDA CSV.
- **Student verification:** Checked values against log.csv and the EDA CSVs, and viewed the page in the browser.
- **Affected files/sections:** docs/assignment3/m2.html
- **Responsible member:** Dang Thanh Phu

  ### Entry A3-11

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M2 — Slide deck review and E1a removal (Part B)
- **Prompt summary:** Asked to make the experimental-design slide clearer, remove the dropped E1a ablation from the Canva deck, and check every slide number against the repo results.
- **AI contribution:** Edited slides 9, 10, 13 and 23 in Canva (removed E1a, renamed E1b to E1, rebuilt slide 13 layout, added the "E1 audit vs. D2" row); cross-checked slide numbers against summary.csv, ablation_e1_e2.json, cost.json, m4_conf_stats.json, error_taxonomy.json, per_image.csv and the EDA tables, and listed mismatches per slide.
- **Student verification:** Reviewed the Canva previews before saving and re-checked the per-slide report after pulling the teammate's updated results.
- **Affected files/sections:** Canva deck A3_report (slides 9, 10, 13, 23)
- **Responsible member:** Dang Thanh Phu

### Entry A3-12

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M2 — Short live demo for the presentation
- **Prompt summary:** Asked for a self-contained demo folder that runs the four trained models on a few test frames.
- **AI contribution:** Wrote demo/demo.py (loads M1–M4 bs=8 checkpoints, runs them on 3 test frames with the training preprocessing, prints live vs. reported RMSE, saves depth/error figures, optional LiDAR thinning) and demo/run_demo.ps1; copied the 3 frames and their reference rows into demo/data/.
- **Student verification:** Ran demo.py locally on CPU and confirmed the live per-frame RMSE matches results/a3_error/per_image.csv within 0.01 m; checked the output figures.
- **Affected files/sections:** demo/demo.py, demo/run_demo.ps1, demo/data/ (rgb, lidar, gt, reference.csv), demo/outputs/
- **Responsible member:** Dang Thanh Phu

### Entry A3-13

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M3 Final — EDA and error analysis
- **Prompt summary:** Asked for coding help on the EDA and error-analysis notebooks.
- **AI contribution:** Coding assistance for notebook cells; the student defined what to analyse (sections 3.7–3.9), ran the notebooks and chose what goes in the report.
- **Student verification:** Ran both notebooks; checked split sizes and that test RMSE matches summary.csv.
- **Affected files/sections:** src/colab/eda.ipynb, src/qualitative_support_conflict_error.ipynb; report 1.3–1.5, 3.7–3.9
- **Responsible member:** Dang Thanh Phu

### Entry A3-14

- **Tool:** Claude Code (Anthropic, Claude Opus 5.5)
- **Used by:** Dang Thanh Phu
- **Task:** A3 M3 Final — LaTeX syntax for report 3.7–3.11
- **Prompt summary:** Asked for LaTeX syntax for figures, tables and references.
- **AI contribution:** LaTeX syntax help and fixing figures not showing in Prism.
- **Student verification:** Compiled in Prism and checked all figures and references render.
- **Affected files/sections:** Report 3.7–3.11
- **Responsible member:** Dang Thanh Phu

### Entry A3-15

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Write loss_and_metric.py
- **Prompt summary:** Asked to instruct me how to write m4_loss and masked RMSE in loss_and_metric.py, and then explain the whole file for me
- **AI contribution:** Instruct me how to add m4_loss and explain how it combines the main depth loss and branch losses D1, D2
- **Student verification:** Read the instruction and try to write the file myself, then run training on RTX 5070 Ti
- **Affected files/sections:** loss_and_metric.py
- **Responsible member:** Cao Duc Thanh

### Entry A3-16

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Update train.py
- **Prompt summary:** Asked to instruct me how to update train.py for m3_split and m4_conf, group enc1+enc2 and dec1+dec2 in build_optimizer, and add grad_accum
- **AI contribution:** Explain how to group the two encoders and decoders for the optimizer and how to add grad_accum in train.py
- **Student verification:** Edit train.py myself following the instruction and run M4 training successfully on local GPU
- **Affected files/sections:** train.py
- **Responsible member:** Cao Duc Thanh

### Entry A3-17

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Add m4_conf.yaml
- **Prompt summary:** Asked how to write m4_conf.yaml for Model 4 with batch size 8 and seed 666 matching base.yaml
- **AI contribution:** Give the example config fields for m4_conf.yaml
- **Student verification:** Write m4_conf.yaml, check the settings with the other models, and run train.py with it
- **Affected files/sections:** m4_conf.yaml
- **Responsible member:** Cao Duc Thanh

### Entry A3-18

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Write ablation.py
- **Prompt summary:** Asked to help write ablation.py for E1 confidence fusion and E2 LiDAR sparsity tests, and plot a3_ablation_e2.png
- **AI contribution:** Give the script logic for running E1 and E2 evaluation without retraining and plotting a3_ablation_e2.png
- **Student verification:** Adapt and run ablation.py on RTX 5070 Ti, then check all numbers in ablation_e1_e2.json and the plot a3_ablation_e2.png
- **Affected files/sections:** ablation.py, ablation_e1_e2.json, a3_ablation_e2.png
- **Responsible member:** Cao Duc Thanh

### Entry A3-19

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Writing report
- **Prompt summary:** Asked to help organize ideas, suggest content covering the handbook requirements for my sections, and check the report.
- **AI contribution:** Organized ideas, suggested content, and reviewed the draft.
- **Student verification:** Wrote the report based on the suggestions, then checked all numbers against summary.csv, ablation_e1_e2.json, and cost.json.
- **Affected files/sections:** Assignment 3 Report
- **Responsible member:** Cao Duc Thanh

### Entry A3-20

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Creating slides
- **Prompt summary:** Asked to create slides based on our work for the video presentation, similar to A2_report.pptx.
- **AI contribution:** Provided the slides for our presentation.
- **Student verification:** Read the slides and checked every detail and number on each slide.
- **Affected files/sections:** Video and slide of Assignment 3
- **Responsible member:** Cao Duc Thanh

### Entry A3-21

- **Tool:** Gemini 4 Hydrogen
- **Used by:** Cao Duc Thanh
- **Task:** A3 M3 — Creating M3 GitHub page
- **Prompt summary:** Asked to make the Assignment 3 M3 page (m3.html) and update assignment3.html like Assignment 2 with report, slides, and YouTube links.
- **AI contribution:** Created m3.html and updated assignment3.html with the new links.
- **Student verification:** Opened the files and checked all report, slides, and YouTube links in assignment3.html and m3.html.
- **Affected files/sections:** m3.html, assignment3.html, Assignment3_M3_RTX5090.pdf, Assignment3_Slides_RTX5090.pdf
- **Responsible member:** Cao Duc Thanh