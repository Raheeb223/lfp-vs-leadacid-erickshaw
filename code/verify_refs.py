"""Verify bibliographic metadata of cited works against Crossref (by DOI, or by title query)."""
import json, sys, time, urllib.request, urllib.parse

DOIS = {
 "naumann2018": "10.1016/j.est.2018.01.019",
 "naumann2020": "10.1016/j.jpowsour.2019.227666",
 "wang2011": "10.1016/j.jpowsour.2010.11.134",
 "schmalstieg2014": "10.1016/j.jpowsour.2014.02.012",
 "xu2018": "10.1109/TSG.2016.2578950",
 "sarasketa2014": "10.1016/j.jpowsour.2014.07.151",
 "sarasketa2015": "10.1016/j.jpowsour.2014.10.153",
 "schimpe2018": "10.1149/2.1181714jes",
 "keil2016": "10.1149/2.0411609jes",
 "ecker2014": "10.1016/j.jpowsour.2013.09.143",
 "preger2020": "10.1149/1945-7111/abae37",
 "severson2019": "10.1038/s41560-019-0356-8",
 "vetter2005": "10.1016/j.jpowsour.2005.01.006",
 "birkl2017": "10.1016/j.jpowsour.2016.12.011",
 "edge2021": "10.1039/D1CP00359C",
 "hu2012": "10.1016/j.jpowsour.2011.10.065",
 "sobol2001": "10.1016/S0378-4754(00)00270-6",
 "saltelli2010": "10.1016/j.cpc.2009.09.018",
 "herman2017": "10.21105/joss.00097",
 "iwanaga2022": "10.18174/sesmo.18155",
 "ruetschi2004": "10.1016/j.jpowsour.2003.09.005",
 "schiffer2007": "10.1016/j.jpowsour.2006.12.104",
 "dufo2014": "10.1016/j.apenergy.2013.11.021",
 "wenzl2005": "10.1016/j.jpowsour.2004.11.045",
 "may2018": "10.1016/j.est.2017.11.008",
 "schmidt2019": "10.1016/j.joule.2018.12.008",
 "julch2016": "10.1016/j.apenergy.2016.08.165",
 "hasan2020": "10.3390/en13226119",
 "virtanen2020": "10.1038/s41592-019-0686-2",
 "harris2020": "10.1038/s41586-020-2649-2",
 "majumdar2015": "10.1016/j.egypro.2015.11.492",
 "harding2017": "10.1016/j.wdp.2017.10.002",
 "delgado2020": "10.3390/en13164075",
 "omar2014": "10.1016/j.apenergy.2013.09.003",
 "dubarry2009": "10.1016/j.jpowsour.2009.05.036",
 "peterson2010": "10.1016/j.jpowsour.2009.10.010",
 "amine2005": "10.1016/j.elecom.2005.04.018",
 "zheng2016": "10.1016/j.apenergy.2016.09.010",
 "bharathamani2025": "10.1016/j.fub.2025.100097",
 "sethi2023": "10.1016/j.matpr.2023.06.172",
 "gmp_data": "10.17632/k675pxrd83.2",
 "tum_cal_data": "10.17632/kxh42bfgtj.1",
 "tum_cyc_data": "10.17632/6hgyr25h8d.1",
 "sui2021": "10.3390/en14061732",
 "smith2017": "10.23919/ACC.2017.7963578",
 "he2011": "10.3390/en4040582",
 "lairenlakpam2017": None,
 "vutetakis1997": None,
}
QUERIES = {
 "lairenlakpam2017": "Effect of different drive modes on energy consumption of an electric auto rickshaw",
 "vutetakis1997": "Cycle life testing of a 24-V 15-Ah sealed lead-acid aircraft battery Vutetakis",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib reference-check"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def fmt(m):
    au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in m.get("author", [])[:8])
    yr = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
    return f"{au} | {m.get('title',[''])[0]} | {(m.get('container-title') or [''])[0]} | {yr} | vol {m.get('volume','')} | pp {m.get('page','')} | art {m.get('article-number','')} | {m.get('DOI')}"


out = {}
for k, doi in DOIS.items():
    try:
        if doi:
            m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
        else:
            m = get("https://api.crossref.org/works?rows=1&query.bibliographic=" + urllib.parse.quote(QUERIES[k]))["message"]["items"][0]
        out[k] = m
        print(k, "::", fmt(m), flush=True)
    except Exception as e:
        print(k, ":: ERROR", e, flush=True)
    time.sleep(1.2)
json.dump({k: {kk: v.get(kk) for kk in ("author", "title", "container-title", "issued", "volume", "page", "article-number", "DOI", "issue", "publisher", "type")} for k, v in out.items()},
          open(sys.argv[1], "w", encoding="utf-8"), indent=1)
