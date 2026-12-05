"""Fetch day-stamped ALFRED real-time periods and official US release calendars.

Only source-derived CSVs and provenance hashes are saved. Requires network.
Run: python analysis_release_audit/collect_us_daily.py --out analysis_release_audit/external/us_daily
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


HEADERS = {"User-Agent":"Mozilla/5.0 (research reproducibility; source-date audit)"}
ALFRED = "https://alfred.stlouisfed.org/series/downloaddata?seid={}"
G17 = "https://www.federalreserve.gov/releases/G17/release_dates.htm"
BLS = "https://www.bls.gov/schedule/{}/home.htm"


def get(url, data=None):
    request = urllib.request.Request(url, data=data, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_vintage_dates(form_html):
    block=re.search(r'<select id="form_selected_vintage_dates".*?</select>',form_html,re.S)
    if not block:
        raise ValueError("No ALFRED vintage-date select control")
    return re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"',block.group())


def alfred_series(series, start_vintage, end_vintage, obs_start, obs_end):
    url=ALFRED.format(series)
    page=get(url)
    dates=[d for d in read_vintage_dates(page.decode()) if start_vintage<=d<=end_vintage]
    if not dates or dates[-1]<end_vintage[:4]+"-01-01":
        raise ValueError(f"ALFRED vintage list incomplete: {series}")
    result={"series":series,"form_url":url,"form_sha256":sha(page),
            "first_selected_vintage":dates[0],"last_selected_vintage":dates[-1],
            "selected_vintage_count":len(dates),"csv":{},"zip_sha256":{}}
    basic=[("form[units]","lin"),("form[obs_start_date]",obs_start),
           ("form[obs_end_date]",obs_end),("form[file_format]","csv"),
           ("form[download_data]","Download data")]
    for file_type,tag in ((1,"periods"),(4,"first")):
        fields=basic+[("form[file_type]",str(file_type))]+[("form[selected_vintage_dates][]",d) for d in dates]
        zipped=get(url,urllib.parse.urlencode(fields).encode())
        if not zipped.startswith(b"PK\x03\x04"):
            problem=re.findall(r'<p class="error">(.*?)</p>',zipped.decode(errors="replace"),re.S)
            raise ValueError(f"ALFRED download failed {series} {tag}: {problem[:2]}")
        archive=zipfile.ZipFile(io.BytesIO(zipped))
        members=[n for n in archive.namelist() if n.endswith(".csv")]
        assert len(members)==1
        result["csv"][tag]=archive.read(members[0])
        result["zip_sha256"][tag]=sha(zipped)
    return result


def official_ip_calendar(page):
    text=html.unescape(re.sub(r'<[^>]+>',' ',page.decode(errors="replace")))
    months="January|February|March|April|May|June|July|August|September|October|November|December"
    pattern=rf'\b({months})\s+(20\d{{2}})\s+(\d{{1,2}}-(?:{months})-20\d{{2}})'
    rows=[]
    for month,year,date in re.findall(pattern,text):
        d=pd.Timestamp(datetime.strptime(date,"%d-%B-%Y"))
        if str(d.to_period("M"))!=str(pd.Period(f"{month} {year}",freq="M")):
            raise AssertionError(f"G17 row mismatch: {month} {year} {date}")
        rows.append((str(d.to_period("M")),d.date().isoformat()))
    return dict(rows)


def official_cpi_calendar(year_pages):
    rows=[]
    for year,page in year_pages.items():
        text=page.decode(errors="replace")
        for match in re.finditer(r'<tr\b[^>]*>(.*?)</tr>',text,re.S|re.I):
            tr=match.group(1)
            if not re.search(r'<strong>Consumer Price Index</strong>',tr,re.I):
                continue
            dt=re.search(r'<td class="date-cell">\s*<p>(.*?)</p>',tr,re.S|re.I)
            ref=re.search(r'for\s+([A-Za-z]+)\s+(\d{4})',tr,re.I)
            if dt is None or ref is None:
                raise ValueError(f"Malformed BLS CPI release row in {year}")
            date=pd.Timestamp(re.sub('<[^>]+>','',dt.group(1)).split(",",1)[1].strip())
            month=pd.Period(f"{ref.group(1)} {ref.group(2)}",freq="M")
            rows.append((str(month+1),date.date().isoformat(),str(month),year))
    frame=pd.DataFrame(rows,columns=["vintage_month","release_date","reference_month","calendar_year"])
    if frame.vintage_month.duplicated().any():
        raise AssertionError("Duplicate CPI vintage month in BLS yearly schedules")
    return dict(zip(frame.vintage_month,frame.release_date)),frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("analysis_release_audit/external/us_daily"))
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    tasks={
        "INDPRO":("2009-01-01","2025-02-28","1997-01-01","2024-12-31"),
        "CPIAUCSL":("2009-01-01","2025-02-28","1997-01-01","2024-12-31"),
        "GDPC1":("2008-01-01","2025-02-28","2007-01-01","2024-12-31"),
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={sid:pool.submit(alfred_series,sid,*args) for sid,args in tasks.items()}
        results={sid:f.result() for sid,f in futures.items()}
    provenance={"retrieved_utc":datetime.now(timezone.utc).isoformat(),"series":{}}
    for sid,result in results.items():
        provenance["series"][sid]={k:v for k,v in result.items() if k!="csv"}
        for tag,csv_bytes in result["csv"].items():
            destination=out/f"{sid}_{tag}.csv"
            destination.write_bytes(csv_bytes)
            provenance["series"][sid][f"{tag}_csv_sha256"]=sha(csv_bytes)
            print(sid,tag,"bytes",len(csv_bytes),"vintages",result["selected_vintage_count"],flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        g17_future=pool.submit(get,G17)
        years={year:pool.submit(get,BLS.format(year)) for year in range(2018,2025)}
        g17_page=g17_future.result();year_pages={y:f.result() for y,f in years.items()}
    provenance["g17"]={"url":G17,"sha256":sha(g17_page)}
    provenance["bls_years"]={str(y):{"url":BLS.format(y),"sha256":sha(page)} for y,page in year_pages.items()}
    ip_calendar=official_ip_calendar(g17_page)
    cpi_calendar,bls_rows=official_cpi_calendar(year_pages)
    if not ip_calendar or len(bls_rows)<70:
        raise AssertionError("Agency release calendars incomplete")
    agency=[]
    for sid,calendar,url in (("INDPRO",ip_calendar,G17),("CPIAUCSL",cpi_calendar,"https://www.bls.gov/schedule/YYYY/home.htm")):
        first=pd.read_csv(out/f"{sid}_first.csv")
        first["observation_month"]=pd.PeriodIndex(first.period_start_date,freq="M")
        target=first[first.observation_month.between(pd.Period("2018-12","M"),pd.Period("2024-11","M"))]
        for rr in target.itertuples(index=False):
            vm=str(rr.observation_month+1)
            official=calendar.get(vm)
            if official is None:
                raise ValueError(f"Missing official calendar {sid} {vm}")
            agency.append({"series":sid,"reference_month":str(rr.observation_month),
                           "vintage_month":vm,"alfred_first_date":rr.realtime_start_date,
                           "agency_release_date":official,"date_match":official==rr.realtime_start_date,
                           "agency_url":G17 if sid=="INDPRO" else BLS.format(pd.Period(vm,"M").year),
                           "alfred_download_url":ALFRED.format(sid)})
    checks=pd.DataFrame(agency)
    checks.to_csv(out/"us_release_date_crosscheck.csv",index=False)
    if not checks.date_match.all():
        print("Agency / ALFRED date discrepancies:",checks[~checks.date_match].to_string(index=False),flush=True)
    provenance["date_crosscheck"]={"n":len(checks),"matching":int(checks.date_match.sum()),
                                    "mismatches":int((~checks.date_match).sum())}
    (out/"source_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print("Release-day crosscheck",provenance["date_crosscheck"])


if __name__=="__main__":
    main()
