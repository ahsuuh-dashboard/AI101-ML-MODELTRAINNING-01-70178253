"""Render two-page, double-column reports from the saved experiment metrics."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parent
PAGE_W, PAGE_H = A4
MARGIN, GUTTER = 39, 19
WIDTH = (PAGE_W-2*MARGIN-GUTTER)/2
BODY = ParagraphStyle("body",fontName="Times-Roman",fontSize=10,leading=12)
SMALL = ParagraphStyle("small",parent=BODY,fontSize=8.5,leading=10)
HEADING = ParagraphStyle("head",parent=BODY,fontName="Times-Bold",fontSize=10.5)
DISCLOSURE = ("OpenAI Codex (GPT-6) generated the experimental code, report draft and accompanying documentation. "
              "The student should rerun the notebook and verify each result before submission.")

def p(text):
    return ("p",text)
def h(text):
    return ("h",text)
def table(rows):
    return ("t",rows)
def fig(name,caption):
    return ("f",(name,caption))
def fmt(x):
    return f"{x:.3f}"

def a1(m):
    n=m["results"][m["selected"]]
    t=m["results"]["Recall threshold"]
    r=m["results"]["Correlation ablation"]
    settings=[["Model","Search","Selected"]]
    for name, search, _ in [("Logistic","Fixed C=1",""),("RBF SVM","C: .1, 1, 10, 100; gamma: scale, .005, .05",""),
                         ("Forest","Depth: 4, 8, none; leaf: 1, 3, 6","")]:
        model_name={"Logistic":"Logistic regression","RBF SVM":"RBF SVM","Forest":"Random forest"}[name]
        chosen=", ".join(f"{k.split('__')[-1]}={v}" for k,v in m["cv"][model_name][2].items())
        settings.append([name,search,chosen])
    scores=[["Model","Acc.","Prec.","Recall","F1","AUC"]]
    for name, row in m["results"].items():
        label={"Logistic regression":"Logistic","Random forest":"Forest",
               "Recall threshold":"Lower cutoff","Correlation ablation":"Filtered"}.get(name,name)
        scores.append([label,*[fmt(row[k]) for k in ["accuracy","precision","recall","f1","auc"]]])
    cv=[["Model","Mean F1","SD"]]+[[name,fmt(v[0]),fmt(v[1])] for name,v in m["cv"].items()]
    return [
        [h("I. Introduction"),p(f"Missed malignancies motivate comparing classifiers at both their default and recall-oriented operating points. {m['selected']} led cross-validation. Its training-selected threshold produced held-out malignant recall of {fmt(t['recall'])}."),
         h("II. Problem Statement"),p("The input is a vector of quantitative cell-nucleus measurements. The target is malignant (positive) or benign. Model selection uses malignant F1, with recall and ROC-AUC reported alongside it."),
         h("III. Dataset Used"),p("The Breast Cancer Wisconsin (Diagnostic) dataset [1] contains measurements extracted from digitized fine-needle aspirate images. Ten properties of the nuclei are summarized as mean, standard error and worst. The data were loaded from scikit-learn [2]."),
         h("IV. Dataset Statistics"),table([["Property","Value"],["Samples",str(m["train_n"]+m["test_n"])],["Numeric predictors","30"],["Benign / malignant","357 / 212"],["Missing values",str(m["missing"])],["Training / test",f"{m['train_n']} / {m['test_n']}"]]),
         fig("eda.png","Fig. 1. Training label counts and correlations. Radius, perimeter and area are strongly correlated.")],
        [h("V. Methodology"),p("<b>A. Learning setting.</b> Logistic regression provides a linear baseline. The RBF SVM models nonlinear separation, and the forest captures feature interactions."),
         p("<b>B. Data split.</b> A stratified 80/20 split used seed 42. Standardization was fit inside each training fold. Model selection used stratified five-fold F1. Nested out-of-fold probabilities set the highest cutoff at or below 0.5 with training recall of at least 0.95."),
         p("<b>C. Parameter settings.</b> Grid search tuned the SVM and forest. The forest used 150 trees."),table(settings),
         h("VI. Results and Analysis"),table(cv),p(f"The training-only cutoff was {fmt(m['threshold'])}, with out-of-fold recall {fmt(m['oof_recall'])}. OOF precision changed from {fmt(m.get('oof_precision_default',0))} to {fmt(m.get('oof_precision_selected',0))}. The test set was reserved for final evaluation.")],
        [h("VI. Results and Analysis (continued)"),table(scores),fig("evaluation.png","Fig. 2. Test ROC curves and confusion matrix at the selected operating point."),
         table([["Operating point","TN","FP","FN","TP"],
                ["Default",n["tn"],n["fp"],n["fn"],n["tp"]],
                ["Recall cutoff",t["tn"],t["fp"],t["fn"],t["tp"]]]),
         p(f"At the selected cutoff, false negatives were {t['fn']} compared with {n['fn']} at default, and false positives were {t['fp']} compared with {n['fp']}. Precision changed by {100*(t['precision']-n['precision']):+.1f} percentage points. The held-out recall fell short of the 0.95 target. A benign-only rule reaches {m['majority']:.1%} test accuracy while missing every malignancy.")],
        [h("Feature contribution and ablation"),
         p("The leading fitted feature scores were "+", ".join(f"{escape(k)} ({v:.3f})" for k,v in list(m["importance"].items())[:4])+". For an RBF SVM these are training permutation F1 drops, since the kernel has no linear coefficients. Correlated measurements can substitute for one another."),
         p(f"A training-only |r| ≥ 0.95 filter removed {m['dropped']} predictors using the same model settings. Test F1 changed from {fmt(n['f1'])} to {fmt(r['f1'])}, and AUC from {fmt(n['auc'])} to {fmt(r['auc'])}. The single split leaves uncertainty about stability across samples."),
         h("VII. Conclusion"),p(f"{m['selected']} led the cross-validation comparison. The recall-oriented cutoff produced {fmt(t['recall'])} recall and {fmt(t['precision'])} precision on the test set. An external dataset would be needed to estimate transportability."),
         h("AI Use Disclosure"),p(DISCLOSURE),
         h("References"),p("[1] W. Wolberg et al., Breast Cancer Wisconsin (Diagnostic), UCI ML Repository, 1993. doi:10.24432/C5DW2B. CC BY 4.0."),
         p("[2] F. Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR, 2011.")],
    ]

def b3(m):
    results=m["results"]
    scores=[["Model","Acc.","Macro","Weighted","MAE"]]
    for k,v in results.items():
        label=k.replace("Logistic regression","LR").replace("Linear SVM","SVM").replace("Random forest","RF").replace(" (weighted)"," (w)").replace(" (unweighted)","")
        scores.append([label,fmt(v["accuracy"]),fmt(v["macro_f1"]),fmt(v["weighted_f1"]),fmt(v["ordinal_mae"])])
    choice=m["best"]
    best=results[choice]
    swaps=max(m["adjacent"],key=m["adjacent"].get)
    explanations = [
        ("the fringe was too long", "The reviewer praised the dress and adapted by choosing a petite size. The fit complaint could make the sentiment resemble a four-star review."),
        ("i'm returning the jacket", "The sizing complaint and return are strong negative cues, even though the reviewer liked the jacket and awarded five stars."),
        ("otherwise - love it!", "The review has a strong fit complaint and a short positive qualifier. The model appears to have weighted the complaint more heavily."),
    ]
    examples = []
    for e, (quote, reason) in zip(m["examples"], explanations):
        if quote.casefold() not in e["review"].casefold():
            quote, reason = e["review"][:90], "Review the full prediction and text in the notebook."
        examples.append(p(f"<b>Actual {e['actual']}, predicted {e['predicted']} stars.</b> “{escape(quote)}” {reason}"))
    return [
        [h("I. Introduction"),p(f"Star prediction can help summarize customer feedback at scale. The validation-selected {choice} achieved test macro-F1 of {fmt(best['macro_f1'])}."),
         h("II. Problem Statement"),p("Predict an ordered rating from the review and product/customer fields. Macro-F1 weights each class equally, and ordinal MAE measures error in stars."),
         h("III. Dataset Used"),p("The Women's E-Commerce Clothing Reviews dataset contains anonymized customer reviews with product categories and reviewer age [1]. The experiment used a public CSV mirror [2]. The original Kaggle release is CC0 1.0."),
         p("Empty review texts were removed and the title and review were concatenated. Recommended IND was excluded because it is elicited alongside the target rating."),
         h("IV. Dataset Statistics"),table([["Property","Value"],["Raw / retained",f"{m['raw']:,} / {m['clean']:,}"],
              ["Missing reviews",m["missing"]],["Ratings 1–5"," / ".join(map(str,m["counts"]))],
              ["Train / validation / test",f"{m['train']:,} / {m['val']:,} / {m['test']:,}"],
              ["Mean train words / terms",f"{m['mean_words']:.1f} / {m['vocabulary']:,}"]]),
         fig("eda.png","Fig. 1. Training ratings, review length, age and department.")],
        [h("V. Methodology"),p("<b>A. Learning setting.</b> Supervised multiclass classification compares logistic regression, linear SVM and random forest, with and without balanced weights."),
         p("<b>B. Data split.</b> A stratified 70/15/15 split used seed 42. Validation macro-F1 selected hyperparameters and the final model. The train-fitted pipeline uses unigram/bigram TF-IDF, median-imputed and scaled numeric features and one-hot categories with unknowns ignored."),
         p("<b>C. Parameter settings.</b> TF-IDF uses min_df=3, sublinear TF, and a 20,000-term cap. The numeric features are age, log(1 + feedback count), and review word count. The forest used 100 trees and minimum leaf size 2."),
         table([["Model and weights","Grid","Selected"]]+[[k.replace("('","").replace("', True)"," (w)").replace("', False)",""),
                ".5 / 2" if "Logistic" in k else ".25 / 1" if "SVM" in k else "35 / none",str(v[1])] for k,v in m["candidates"].items()]),
         h("VI. Results and Analysis"),table(scores)],
        [h("VI. Results and Analysis (continued)"),fig("confusion.png","Fig. 2. Test confusion matrix for the validation-selected model."),
         p("Held-out recall for stars 1–5 was "+", ".join(fmt(v) for v in best["recall"])+". See the notebook for recall by rating for all runs."),
         p(f"The most frequent adjacent swap was {swaps} ({m['adjacent'][swaps]} errors). Ratings are ordered, so fuzzy boundaries between adjacent scores can create errors even when sentiment is correctly identified."),
         p(f"Adding structured features changed macro-F1 by {best['macro_f1']-results['text']['macro_f1']:+.3f} relative to text alone. Structured-only macro-F1 was {fmt(results['structured']['macro_f1'])}."),
         table([["Three-class approach","Accuracy","Macro-F1"]]+[[k,fmt(v["accuracy"]),fmt(v["macro_f1"])] for k,v in m["three"].items()]),
         p(f"On identical three-class labels, direct training increased macro-F1 by {m['three']['trained three-class']['macro_f1']-m['three']['mapped five-class']['macro_f1']:+.3f} relative to mapping five-way predictions. The coarser target can support sentiment triage when the business does not need exact stars.")],
        [h("Error examples"),*examples,
         h("VII. Conclusion"),p(f"{choice} was selected on validation macro-F1. The held-out ordinal MAE of {fmt(best['ordinal_mae'])} stars complements class-balanced scoring. Future work could evaluate an ordinal loss."),
         h("AI Use Disclosure"),p(DISCLOSURE),
         h("References"),p("[1] nicapotato, Women's E-Commerce Clothing Reviews, Kaggle."),
         p("[2] AFAgarap, ecommerce-reviews-analysis, GitHub CSV mirror.")],
    ]

def c1(m):
    if m:
        results = [["Method","sacreBLEU","chrF"]] + [[k,fmt(v["sacreBLEU"]),fmt(v["chrF"])] for k,v in m["scores"].items()]
        status = f"Training on {escape(m['hardware'])} took {m['seconds']:.1f} seconds. Both models used the same {m['test_n']} test pairs."
        stats = [["Split","Pairs"],["Training",m["train_n"]],["Validation",m["val_n"]],["Test",m["test_n"]]]
        figures = [fig("loss.png","Fig. 2. Training and validation token loss."),
                   fig("attention_1.png","Fig. 3. Cross-attention for a beam-decoded test example.")]
        marian_label=next(k for k in m["scores"] if k.startswith("MarianMT"))
        bucket_rows = [["Source length","Pairs","Greedy","Beam 4","Marian"]]
        for name, row in m["buckets"].items():
            bucket_rows.append([name.replace("-inf", "+"),row["n"],fmt(row["GRU greedy"]),
                                fmt(row["GRU beam-4"]),fmt(row[marian_label])])
        beam, greedy, marian = (m["scores"][name]["sacreBLEU"] for name in
                                ("GRU beam-4","GRU greedy",marian_label))
        finding=f"On the held-out set, GRU beam search scored {beam:.2f} BLEU and MarianMT scored {marian:.2f}."
        analysis = [table(bucket_rows),
                    p(f"Beam search changed overall GRU BLEU by {beam-greedy:+.2f}. "
                      f"MarianMT scored {marian-beam:+.2f} BLEU relative to the GRU beam run. "
                      "The GRU learned from a capped word vocabulary and a subset of parallel data. "
                      "MarianMT uses subword segmentation and pretrained parameters."),
                    fig("attention_2.png","Fig. 4. A second beam-decoded attention example.")]
        short,long=m["buckets"].get("0-10"),m["buckets"].get("31-inf")
        if short and long:
            analysis.insert(1,p(f"GRU beam BLEU was {short['GRU beam-4']:.2f} for sources up to ten tokens "
                                 f"and {long['GRU beam-4']:.2f} for sources of at least 31 tokens. "
                                 "Long test sentences extend beyond the training length filter, "
                                 "and GRU decoding was capped at 45 steps."))
        diagnostics=m.get("diagnostics")
        if diagnostics:
            errors=diagnostics["GRU beam-4"]
            analysis.insert(-1,p(f"Beam outputs contained &lt;unk&gt; in {errors['unknown_sentences']:,} sentences "
                                 f"and repeated a bigram in {errors['repeated_bigram_sentences']:,}. "
                                 "These automatic markers capture vocabulary and repetition problems. "
                                 "The examples also show how fluent fragments can omit source meaning."))
        stats += [["Original training",m["train_filters"]["original"]],
                  ["After training filters",m["train_filters"]["after_no_urdu_script"]]]
    else:
        results = [["Method","sacreBLEU","chrF"],["GRU greedy","Pending","Pending"],
                   ["GRU beam-4","Pending","Pending"],["MarianMT beam-4","Pending","Pending"]]
        status = "Experiment pending. The dataset and model must be available in the same runtime before the test comparison can be measured."
        stats = [["Split","Pairs"],["Planned cleaned train","50,000"],["Validation","Official, filtered"],["Test","Official, full"]]
        figures = []
        analysis = []
        finding=""
    baseline_method = "greedy decoding" if m and "MarianMT greedy" in m["scores"] else "beam width four"
    language = m.get("language_stats") if m else None
    if language:
        en,ur=language["en"],language["ur"]
        description = (
            f"English and Urdu training lengths averaged {en['mean']:.2f} and {ur['mean']:.2f} tokens "
            f"(medians {en['median']:.0f} and {ur['median']:.0f}). The uncapped vocabularies had "
            f"{en['raw_vocabulary']:,.0f} and {ur['raw_vocabulary']:,.0f} types. "
            f"Test OOV rates were {en['oov']:.2%} and {ur['oov']:.2%}.")
    else:
        description = "The notebook records counts after each filter, mean and median lengths, training vocabulary sizes and test OOV rates."
    return [
        [h("I. Introduction"),p("English-to-Urdu translation must handle different word orders and rich Urdu morphology. The experiment compares a trained recurrent encoder–decoder and a pretrained translation model under shared evaluation. "+finding),
         h("II. Problem Statement"),p("Given a sequence of English tokens, generate an Urdu sentence. Compare corpus sacreBLEU and chrF and examine length-sensitive errors."),
         h("III. Dataset Used"),p("OPUS-100 en–ur [1] draws from heterogeneous parallel corpora, including subtitles and documentation. The dataset card lists the license as unknown. The baseline MarianMT model [2] is Apache 2.0."),
         h("IV. Dataset Statistics"),table(stats),p(description),
         *([fig("lengths.png","Fig. 1. Token lengths for cleaned training pairs.")] if m else [])],
        [h("V. Methodology"),p("<b>A. Learning setting.</b> Train a GRU encoder–decoder with Luong-style projected dot-product attention and teacher forcing. Compare against MarianMT with "+baseline_method+"."),
         p("<b>B. Data split.</b> Use official splits and seed 42. Clean training and validation by removing empty pairs, duplicates, length ratios above three, sequences over 30 tokens and targets with no Urdu script. Preserve the official test population and exclude matching held-out pairs from training."),
         p("<b>C. Parameter settings.</b> Word tokenization is transparent and supports interpretable attention plots, at the cost of unknown tokens for rare forms."),
         table([["Setting","Value"],["Vocabulary cap","4,096 each"],["Embedding / GRU width","64 / 96"],
                ["Optimizer / learning rate","AdamW / .001"],["Batch / maximum epochs","96 / 6"],
                ["Early stopping","Validation loss, patience 2"],["GRU decoding","Greedy and beam 4"]])],
        [h("VI. Results and Analysis"),p(status),table(results),*figures,
         p("Ten held-out translations and both scoring signatures are saved in the notebook."),
         *([p("In the Book example, the beam GRU substituted a sign for a book, while MarianMT preserved the key noun. In the diplomat example, the GRU repeated unknown tokens, and MarianMT produced an unrelated question. These examples show both vocabulary failures and errors in conveying the source meaning.")] if m else [])],
        [h("VI. Results and Analysis (continued)"),*analysis,
         p("MarianMT training used OPUS material. Domain or sentence overlap with OPUS-100 may affect the measured comparison. A shared official test split makes the scoring procedure comparable, while an independent corpus would help assess overlap."),
         h("VII. Conclusion"),p("Finalize the comparison after verifying the held-out metrics, attention plots and ten translations in the executed notebook." if not m else
             "The common held-out split provides a direct comparison under sacreBLEU and chrF. Review the generated translations alongside the corpus metrics."),
         h("AI Use Disclosure"),p(DISCLOSURE),
         h("References"),p("[1] B. Zhang et al., Improving Massively Multilingual Neural Machine Translation and Zero-Shot Translation, ACL 2020. doi:10.18653/v1/2020.acl-main.148."),
         p("[2] Helsinki-NLP, opus-mt-en-ur model card, Hugging Face."),
         p("[3] M. Post, A Call for Clarity in Reporting BLEU Scores, WMT 2018.")],
    ]

def draw_column(pdf, items, x, y, root):
    for kind, value in items:
        if kind in ("p","h"):
            flow = Paragraph(value, HEADING if kind=="h" else BODY)
            _, height = flow.wrap(WIDTH, PAGE_H)
            y -= height
            flow.drawOn(pdf,x,y)
            y -= 5 if kind=="p" else 4
        elif kind=="t":
            cells = [[Paragraph(escape(str(v)),SMALL) for v in row] for row in value]
            n=len(cells[0])
            weights=[1.65]+[1]*(n-1) if n>=4 else [1]*n
            flow=Table(cells,colWidths=[WIDTH*v/sum(weights) for v in weights])
            flow.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8edf1")),
                ("LINEBELOW",(0,0),(-1,0),.6,colors.black),
                ("LINEBELOW",(0,-1),(-1,-1),.5,colors.black),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),2),
                ("BOTTOMPADDING",(0,0),(-1,-1),2),("LEFTPADDING",(0,0),(-1,-1),3),
                ("RIGHTPADDING",(0,0),(-1,-1),3)]))
            _,height=flow.wrap(WIDTH,PAGE_H)
            y-=height
            flow.drawOn(pdf,x,y)
            y-=8
        elif kind=="f":
            path,caption=value
            image=ImageReader(str(root/"figures"/path))
            iw,ih=image.getSize()
            width=min(WIDTH,180*iw/ih)
            height=width*ih/iw
            y-=height
            pdf.drawImage(image,x+(WIDTH-width)/2,y,width,height)
            flow=Paragraph(caption,SMALL)
            _,height=flow.wrap(WIDTH,PAGE_H)
            y-=height+3
            flow.drawOn(pdf,x,y)
            y-=8
    if y<42:
        raise ValueError(f"Column overflow in {root.name}: {y:.1f}")
    return y

def render(task, title, make_columns, details):
    root=ROOT/task
    path=root/"metrics.json"
    metrics=json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if metrics is None and task!="C1":
        return
    report=root/"report"
    report.mkdir(exist_ok=True)
    prefix=details.roll+"_" if details.roll else ""
    pdf=canvas.Canvas(str(report/f"{prefix}{task}_Report.pdf"),pagesize=A4)
    pdf.setTitle(f"{task} | {title}")
    columns=make_columns(metrics)
    for i in range(2):
        pdf.setFont("Times-Bold",18 if i==0 else 12)
        pdf.drawCentredString(PAGE_W/2,PAGE_H-48,f"{task}  |  {title}")
        if i==0:
            pdf.setFont("Times-Roman",10)
            if details.name or details.roll or details.section:
                line="  |  ".join(filter(None, (details.name, details.roll, details.section)))
                pdf.drawCentredString(PAGE_W/2,PAGE_H-66,line)
            pdf.drawCentredString(PAGE_W/2,PAGE_H-81,details.repo or "GitHub repository URL")
            if metrics is None:
                pdf.drawCentredString(PAGE_W/2,PAGE_H-96,"DRAFT - EXPERIMENT PENDING")
        top=PAGE_H-(118 if i==0 else 75)
        pdf.line(MARGIN,top+10,PAGE_W-MARGIN,top+10)
        left=draw_column(pdf, columns[2*i],MARGIN,top,root)
        right=draw_column(pdf, columns[2*i+1],MARGIN+WIDTH+GUTTER,top,root)
        example_path=root/"figures/example_translations.png"
        if i==0 and example_path.exists():
            illustration=ImageReader(str(example_path))
            iw,ih=illustration.getSize()
            available=min(left,right)-61
            table_width=min(PAGE_W-2*MARGIN,available*iw/ih)
            table_height=table_width*ih/iw
            table_y=min(left,right)-table_height-5
            pdf.drawImage(illustration,(PAGE_W-table_width)/2,table_y,table_width,table_height)
            pdf.setFont("Times-Roman",8.5)
            pdf.drawString(MARGIN,table_y-11,"Table I. Ten held-out translations. Longer cells are excerpted. Full text is in the notebook and CSV.")
        pdf.setFont("Times-Roman",9)
        pdf.drawCentredString(PAGE_W/2,27,str(i+1))
        pdf.showPage()
    pdf.save()

if __name__=="__main__":
    parser=ArgumentParser()
    for field in ("name","roll","section","repo"):
        parser.add_argument("--"+field)
    options=parser.parse_args()
    render("A1","Breast Cancer Classification",a1,options)
    render("B3","Clothing Review Rating Prediction",b3,options)
    render("C1","English-to-Urdu Translation",c1,options)
