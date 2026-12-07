# AI-101 Machine Learning Across Three Data Modalities

Three reproducible experiments compare models on numerical, mixed tabular and text, and sequence-to-sequence datasets. Each experiment includes an executed Jupyter notebook, a two-page report, figures, and dataset access instructions.

## Experiments

| Task | Features | Held-out result |
| --- | --- | --- |
| [A1 · Numerical](A1/A1_notebook.ipynb) | Breast cancer classification with logistic regression, RBF SVM, random forest, and recall threshold analysis | RBF SVM F1 **0.963**, malignant recall **92.9%** |
| [B3 · Mixed](B3/B3_notebook.ipynb) | Clothing review ratings using TF-IDF, structured features, class weights, and feature ablation | Weighted logistic regression macro-F1 **0.493** |
| [C1 · Sequence-to-sequence](C1/C1_notebook.ipynb) | English-to-Urdu translation with an attention-based GRU, two decoding strategies, and a MarianMT baseline | GRU beam search **2.56 BLEU**, MarianMT greedy **26.45 BLEU** |

## Technology stack

Python, Jupyter, NumPy, pandas, scikit-learn, PyTorch, Hugging Face Transformers and Datasets, SacreBLEU, and Matplotlib. ReportLab generates the PDFs, and the repository also includes editable IEEEtran LaTeX sources.

## Installation

From the repository root, create a virtual environment:

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `& .\.venv\Scripts\Activate.ps1` in PowerShell and then run `python -m pip install -r requirements.txt`. The saved experiments ran on Windows with Python 3.14.6. The course’s Python 3.11 environment was not independently verified.

## Usage

1. Check the data instructions for [A1](A1/data/README.md), [B3](B3/data/README.md), and [C1](C1/data/README.md).
2. Start Jupyter with `python -m jupyter lab` and run the notebook in its task directory.
3. After running C1, run `python render_translation_examples.py` to regenerate the bilingual example figure.
4. Run `python render_reports.py --repo https://github.com/ahsuuh-dashboard/AI101-ML-MODELTRAINNING-01-70178253` to regenerate the reports.

C1 supports CPU and CUDA. A1 uses the dataset packaged with scikit-learn. B3 needs the reviews CSV or access to its public mirror. C1 needs the OPUS-100 English–Urdu data and MarianMT weights.

Reports: [A1](A1/report/A1_Report.pdf), [B3](B3/report/B3_Report.pdf), and [C1](C1/report/C1_Report.pdf).

## Screenshots

| A1 · ROC and confusion matrix | B3 · Rating errors | C1 · Training and validation loss |
| --- | --- | --- |
| ![A1 ROC curves and confusion matrix](A1/figures/evaluation.png) | ![B3 five-class confusion matrix](B3/figures/confusion.png) | ![C1 training and validation loss](C1/figures/loss.png) |

## License and disclosure

The project code is released under the [MIT License](LICENSE). Datasets, pretrained weights, and excerpts retain their upstream terms. See the per-task data notes for citations and [AI use disclosure](AI_DISCLOSURE.md) for assistance details.
