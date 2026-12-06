"""P01.2 novelty search: query the public arXiv API for S1-S9 (all-time and 22 Nov-1 Dec 2026 window).

Run: python3 tools/novelty_arxiv_search.py > docs/novelty_search/arxiv_api_<date>.json
Edit WINDOW for a later re-check (Week 10).
"""
import json, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
Q = {
 "S1": 'all:UAV AND all:federated AND (all:Byzantine OR all:poisoning)',
 "S2": 'all:UAV AND all:blockchain AND (all:explainable OR all:SHAP)',
 "S3": '(all:UAV OR all:drone) AND all:"Hyperledger Fabric" AND (all:anomaly OR all:attack OR all:trust)',
 "S4": 'all:SHAP AND (all:manipulation OR all:fool OR all:"cherry-picking") AND (all:audit OR all:verifiable)',
 "S5": 'all:blockchain AND (all:SHAP OR all:"explainable AI") AND (all:audit OR all:provenance)',
 "S6": 'all:"verifiable explanations" OR all:"explanation integrity" OR all:"proof of explanation" OR all:"explanation provenance"',
 "S7": 'all:federated AND all:blockchain AND (all:registry OR all:provenance) AND (all:explainable OR all:SHAP)',
 "S8": '(all:replay OR all:reproducible OR all:deterministic) AND (all:explanation OR all:inference) AND (all:blockchain OR all:ledger) AND all:audit',
 "S9": '(all:UAV OR all:drone) AND (all:medical OR all:healthcare) AND all:blockchain AND (all:federated OR all:"machine learning")',
}
import os
WINDOW = os.environ.get("NOVELTY_WINDOW", "submittedDate:[202611220000 TO 202612012359]")
def run(q, n=0):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "start": 0, "max_results": n, "sortBy": "submittedDate", "sortOrder": "descending"})
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "novelty-search-script/0.1"}), timeout=60) as r:
        root = ET.fromstring(r.read())
    total = int(root.find("o:totalResults", NS).text)
    items = [(e.find("a:id", NS).text.rsplit("/", 1)[-1], e.find("a:published", NS).text[:10], " ".join(e.find("a:title", NS).text.split())) for e in root.findall("a:entry", NS)]
    return total, items
out = {}
for k, q in Q.items():
    t_all, top = run(q, 12); time.sleep(3.5)
    t_win, win = run(f"({q}) AND {WINDOW}", 25); time.sleep(3.5)
    out[k] = {"query": q, "total_all": t_all, "total_window": t_win, "top_recent": top, "window_hits": win}
    print(f"{k}: all={t_all} window={t_win}", file=sys.stderr)
json.dump(out, sys.stdout, indent=1)
