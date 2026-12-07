"""Typeset the example translations in a compact bilingual figure."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from arabic_reshaper import reshape
from bidi.algorithm import get_display

ROOT = Path(__file__).resolve().parent
FONT_PATHS = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]

def create_examples(task, font_path):
    with (task/"translation_examples.csv").open(encoding="utf-8",newline="") as f:
        examples = list(csv.DictReader(f))
    marian = next(key for key in examples[0] if key.startswith("MarianMT"))
    columns = [("English", "English"), ("Reference", "Reference Urdu"),
               ("GRU greedy", "GRU greedy"), ("GRU beam-4", "GRU beam 4"),
               (marian, marian.replace("beam-4","beam 4"))]
    col_width, height = 365, 67
    size = (col_width*len(columns), 44+height*len(examples))
    image = Image.new("RGB",size,"white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path),26)
    draw.rectangle((0,0,size[0],43),fill="#e8edf1")
    def wrap(text, rtl):
        visual = (lambda text: get_display(reshape(text), base_dir="R")) if rtl else (lambda text:text)
        lines, current = [], ""
        for word in text.split():
            candidate = (current+" "+word).strip()
            if len(candidate)>1 and draw.textlength(visual(candidate),font=font)>col_width-20:
                if current:
                    lines.append(current)
                current=word
            else:
                current=candidate
        if current:
            lines.append(current)
        if len(lines)>2:
            lines=lines[:2]
            lines[1]=lines[1]+" …"
        clipped = []
        for line in lines:
            while len(line)>1 and draw.textlength(visual(line),font=font)>col_width-20:
                line=line[:-2].rstrip()+"…"
            clipped.append(visual(line))
        return clipped

    for j, (key,label) in enumerate(columns):
        x=j*col_width
        draw.text((x+10,8),label,font=font,fill="#17212b")
        for i, example in enumerate(examples):
            y=44+i*height
            if i%2==1:
                draw.rectangle((x,y,x+col_width-1,y+height-1), fill="#f5f7f8")
            rtl=key!="English"
            for line_num,line in enumerate(wrap(example[key],rtl)):
                horizontal=x+col_width-10-draw.textlength(line,font=font) if rtl else x+10
                draw.text((horizontal,y+4+29*line_num),line,font=font,fill="#17212b")
    draw.line((0,size[1]-1,size[0],size[1]-1),fill="#718190",width=2)
    (task/"figures").mkdir(exist_ok=True)
    image.save(task/"figures/example_translations.png")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--font",type=Path)
    args=parser.parse_args()
    font_path=args.font or next((p for p in FONT_PATHS if p.is_file()),None)
    if font_path is None:
        parser.error("Provide a Unicode TrueType font that supports Urdu with --font.")
    create_examples(ROOT/"C1",font_path)
