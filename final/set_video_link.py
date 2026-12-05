"""Put the real demo-video link into the deck (title slide button, thank-you slide button and its text).

Usage (Mac or Colab):  pip install python-pptx
    python set_video_link.py 541_final_presentation_Zardosht_Mohammed.pptx https://youtu.be/XXXXXXXX
Then open the .pptx in PowerPoint or Keynote -> Export as PDF -> keep the name 541_final_presentation_Zardosht_Mohammed.pdf
"""
import sys
from pptx import Presentation

PLACEHOLDER = 'https://youtu.be/REPLACE_WITH_YOUR_VIDEO_ID'

def main(path, url):
    prs = Presentation(path); n = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame: continue
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    if r.hyperlink.address == PLACEHOLDER: r.hyperlink.address = url; n += 1
                    if PLACEHOLDER in r.text: r.text = r.text.replace(PLACEHOLDER, url); n += 1
    prs.save(path)
    print(f'updated {n} link(s) / text(s) in {path}')
    if n == 0: print('nothing replaced: the link was already set, or the placeholder text was edited by hand')

if __name__ == '__main__':
    if len(sys.argv) != 3 or not sys.argv[2].startswith('http'):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
