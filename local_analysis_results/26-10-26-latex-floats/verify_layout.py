"""Check that the comparison float and all figure captions survive PDF layout."""
import argparse
import json
import re
from pathlib import Path

import pymupdf

parser = argparse.ArgumentParser()
parser.add_argument("pdf", type=Path)
args = parser.parse_args()
document = pymupdf.open(args.pdf)
texts = [page.get_text() for page in document]
comparison_pages = [i for i, text in enumerate(texts) if "Adiabatic comparison" in text]
assert len(comparison_pages) == 1, "Expected exactly one comparison figure"
page_index = comparison_pages[0]
assert "Comparing three methods" in texts[page_index], "Comparison caption missing: the float is clipped"
assert "Full numerical" in texts[page_index], "Comparison legend missing: the figure is incomplete"
captions = [int(n) for text in texts for n in re.findall(r"FIG\.\s+(\d+)\.", text)]
assert sorted(captions) == list(range(1, 11)), f"Missing or duplicate figure captions: {captions}"
page = document[page_index]
caption_rects = page.search_for("Comparing three methods")
assert caption_rects and all(page.rect.contains(rect) for rect in caption_rects)
print(json.dumps({"passed": True, "pages": len(document),
                  "comparison_page": page_index + 1, "figure_captions": captions}, indent=2))
