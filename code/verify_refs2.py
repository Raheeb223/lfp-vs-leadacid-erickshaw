import json, time, urllib.request, urllib.parse
Q = {
 "sarasketa2014": "Calendar ageing analysis of a LiFePO4/graphite cell with dynamic model validations towards realistic lifetime predictions",
 "hu2012": "A comparative study of equivalent circuit models for Li-ion batteries Hu Li Peng",
 "ruetschi2004": "Aging mechanisms and service life of lead-acid batteries Ruetschi",
 "schiffer2007": "Model prediction for ranking lead-acid batteries according to expected lifetime in renewable energy systems and autonomous power-supply systems",
 "harding2017": "Explaining the rapid emergence of battery-rickshaws in New Delhi supply-demand regulation and political mobilisation",
}
for k, q in Q.items():
    u = "https://api.crossref.org/works?rows=2&query.bibliographic=" + urllib.parse.quote(q)
    r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib reference-check"}), timeout=30))
    for m in r["message"]["items"][:2]:
        au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in m.get("author", [])[:8])
        yr = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        print(k, "::", au, "|", m.get("title", [""])[0], "|", (m.get("container-title") or [""])[0], "|", yr, "| vol", m.get("volume"), "| pp", m.get("page"), "|", m.get("DOI"))
    time.sleep(1.2)
