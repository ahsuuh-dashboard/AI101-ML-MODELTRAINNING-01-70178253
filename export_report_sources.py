"""Export editable IEEEtran sources from the same content as the checked PDFs."""
import argparse
from html import unescape
import json
from pathlib import Path
import re

from render_reports import ROOT, a1, b3, c1

ESCAPES = {
    "\\":r"\textbackslash{}", "{":r"\{", "}":r"\}", "%":r"\%", "&":r"\&", "_":r"\_",
    "$":r"\$", "#":r"\#", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}",
    "≥":r"\(\geq\)", "≤":r"\(\leq\)", "→":r"\(\to\)", "±":r"\(\pm\)",
    "“":"``", "”":"''", "’":"'", "–":"--", "—":"---", "…":r"\ldots{}",
}

def escape_tex(text):
    chunks = re.split(r"(<b>|</b>)",str(text))
    parts = []
    for chunk in chunks:
        if chunk == "<b>":
            parts.append(r"\textbf{")
        elif chunk == "</b>":
            parts.append("}")
        else:
            parts.append("".join(ESCAPES.get(char,char) for char in unescape(chunk)))
    return "".join(parts)

def encode_blocks(blocks):
    for kind, value in blocks:
        if kind=="h":
            yield r"\subsection*{"+escape_tex(value)+"}"
        elif kind=="p":
            yield escape_tex(value)+"\n"
        elif kind=="t":
            yield r"\par\smallskip{\scriptsize"
            yield r"\setlength{\tabcolsep}{2pt}\noindent\begin{tabularx}{\columnwidth}{@{}"+r">{\raggedright\arraybackslash}X"*len(value[0])+"@{}}"
            yield r"\toprule"
            for i,row in enumerate(value):
                yield " & ".join(escape_tex(cell) for cell in row)+r" \\"
                if i==0:
                    yield r"\midrule"
            yield r"\bottomrule\end{tabularx}}\par\smallskip"
        elif kind=="f":
            name, caption=value
            yield r"\begin{center}\includegraphics[width=.84\columnwidth]{../../figures/"+name+"}"
            yield r"\par{\footnotesize "+escape_tex(caption)+r"}\end{center}"

def main():
    parser=argparse.ArgumentParser()
    for field in ("name","roll","section","repo"):
        parser.add_argument("--"+field, default="")
    args=parser.parse_args()
    tasks=[
        ("A1","Breast Cancer Classification",a1),
        ("B3","Clothing Review Rating Prediction",b3),
        ("C1","English-to-Urdu Translation",c1),
    ]
    for task,title,contents in tasks:
        folder=ROOT/task
        output=folder/"report/source"
        output.mkdir(parents=True,exist_ok=True)
        metrics=folder/"metrics.json"
        data=json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else None
        if data is None and task!="C1":
            continue
        source=[
            r"\documentclass[a4paper,10pt,conference]{IEEEtran}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{graphicx,booktabs,tabularx,hyperref}",
            r"\title{"+escape_tex(f"{task} | {title}")+"}",
            r"\author{\IEEEauthorblockN{"+escape_tex(args.name or "AI-101 Project")+"}",
            r"\IEEEauthorblockA{"+escape_tex(" | ".join(filter(None,(args.roll,args.section))))+r"\\",
            escape_tex(args.repo or "GitHub repository URL")+"}}",
            r"\begin{document}",r"\maketitle",
        ]
        columns=contents(data)
        if (folder/"figures/example_translations.png").exists():
            source.extend([r"\begin{figure*}[t]\centering",
                r"\includegraphics[width=.85\textwidth]{../../figures/example_translations.png}",
                r"\caption{Ten held-out translations. Longer cells are excerpted.}\end{figure*}"])
        for c in columns:
            source.extend(encode_blocks(c))
        source.append(r"\end{document}")
        tag=f"{args.roll}_" if args.roll else ""
        (output/f"{tag}{task}_Report.tex").write_text("\n".join(source)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
