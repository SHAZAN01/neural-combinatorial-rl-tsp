"""Put your demo-video link (Loom, Dropbox, Drive, ...) into the deck AND the project website.

Usage, from the repo folder:
    pip3 install python-pptx
    python3 final/set_video_link.py "https://www.loom.com/share/XXXXXXXX"
Then open final/541_final_presentation_Zardosht_Mohammed.pptx -> Export as PDF (same name) -> push.
"""
import sys, os
from pptx import Presentation
HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, '541_final_presentation_Zardosht_Mohammed.pptx')
SITE = os.path.join(HERE, '..', 'docs', 'index.html')
OLD = ['https://youtu.be/REPLACE_WITH_YOUR_VIDEO_ID', 'https://www.loom.com/share/REPLACE_ME']

def main(url):
    prs = Presentation(DECK); n = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            try:
                if shape.click_action.hyperlink.address in OLD: shape.click_action.hyperlink.address = url; n += 1
            except Exception: pass
            if not shape.has_text_frame: continue
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    if r.hyperlink.address in OLD: r.hyperlink.address = url; n += 1
                    for o in OLD:
                        if o in r.text: r.text = r.text.replace(o, url); n += 1
    prs.save(DECK); print(f'deck: {n} link(s) updated')
    if os.path.exists(SITE):
        s = open(SITE, encoding='utf-8').read(); k = sum(s.count(o) for o in OLD)
        for o in OLD: s = s.replace(o, url)
        open(SITE, 'w', encoding='utf-8').write(s); print(f'website: {k} link(s) updated')

if __name__ == '__main__':
    if len(sys.argv) != 2 or not sys.argv[1].startswith('http'): sys.exit(__doc__)
    main(sys.argv[1])
