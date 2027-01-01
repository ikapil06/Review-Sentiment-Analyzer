"""Score one review.   python analyze.py "Sound is great but the battery died in a week" """
import sys

from insights import Analyzer

EXAMPLES = ["Sound is great but the battery died in a week",
            "Worst purchase ever, stopped working after 2 days and no refund",
            "It is okay for the price, nothing special",
            "Wow, broke on the first day. Amazing quality.",
            "very good product nice colour and fast delivery"]

if __name__ == "__main__":
    analyzer = Analyzer()
    for text in sys.argv[1:] or EXAMPLES:
        r = analyzer.analyse(text)
        print(f"\n{text}\n  {r['sentiment']} ({r['confidence']:.0%}){'  mixed opinion' if r['mixed'] else ''}")
        for aspect, hits in r["aspects"].items():
            print(f"  - {aspect}: {', '.join(s for s, _ in hits)}")
