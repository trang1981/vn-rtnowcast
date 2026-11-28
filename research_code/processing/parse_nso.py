"""Parse NSO monthly/quarterly socio-economic reports (text scraped from nso.gov.vn)
into (a) GDP quarterly y/y vintage table and (b) monthly indicator first releases."""
import json,re,pandas as pd
import unicodedata
d=json.load(open('/home/user/nc/raw/nso_reports.json'))
def norm(t):
    t=unicodedata.normalize('NFC',t)
    for a,b in [('hoá','hóa'),('Hoá','Hóa'),('khoả','khỏa')]: t=t.replace(a,b)
    return re.sub(r'\[\d+\]','',t)
for v in d.values():
    v['title']=norm(v['title']); v['paras']=[norm(p) for p in v['paras']]
MW={'Một':1,'Hai':2,'Ba':3,'Tư':4,'Năm':5,'Sáu':6,'Bảy':7,'Tám':8,'Chín':9,'Mười':10,'Mười Một':11,'Mười Hai':12}
QM={'I':3,'II':6,'III':9,'IV':12}; QN={'I':1,'II':2,'III':3,'IV':4}
def num(s): return float(s.replace('.','').replace(',','.'))
def ref_of(title):
    t=title.split('Ngày đăng')[0]
    y=int(re.findall(r'(20\d\d)',t)[-1])
    m=re.search(r'[Qq]uý (IV|III|II|I)\b',t)
    if m: return y,QM[m.group(1)]
    m=re.search(r'tháng (\d{1,2})\b',t)
    if m: return y,int(m.group(1))
    m=re.search(r'tháng (Mười Một|Mười Hai|Mười|Một|Hai|Ba|Tư|Năm|Sáu|Bảy|Tám|Chín)\b',t)
    return y,MW[m.group(1)]
def pub_of(title):
    m=re.search(r'Ngày đăng: (\d\d)/(\d\d)/(\d{4})',title); return f'{m.group(3)}-{m.group(2)}-{m.group(1)}'
PCT=r'(tăng|giảm)\s*(?:khá|cao|mạnh|nhẹ|ở mức|đạt|khoảng|\s)*\s*(\d+(?:,\d+)?)\s*%'
def yoy_in(seg):
    """percent immediately preceding the first 'so với cùng kỳ' in seg"""
    i=seg.find('so với cùng kỳ')
    if i<0: return None
    ms=list(re.finditer(PCT,seg[:i]))
    if not ms: return None
    m=ms[-1]; v=num(m.group(2)); return -v if m.group(1)=='giảm' else v
def first_seg(p):
    return re.split(r'Tính chung|tính chung|Cộng dồn|cộng dồn|Trong đó|trong đó',p)[0]
rows=[];vint=[]
for u,v in d.items():
    y,m=ref_of(v['title']); pub=pub_of(v['title']); P=v['paras']
    r={'ref_month':f'{y}-{m:02d}','release_date':pub,'url':u}
    def grab(anchor,val_unit=None,need=None):
        for p in P:
            if re.search(anchor,p) and (need is None or re.search(need,p)):
                s=first_seg(p); out={'yoy':yoy_in(s)}
                if val_unit:
                    mm=re.search(r'đạt\s*(?:khoảng\s*)?([\d\.]+(?:,\d+)?)\s*'+val_unit,s)
                    out['lvl']=num(mm.group(1)) if mm else None
                if out['yoy'] is not None: return out
        return {}
    o=grab(r'[Cc]hỉ số sản xuất (toàn ngành )?công nghiệp(\s*\(IIP\))? tháng'); r['iip_yoy']=o.get('yoy')
    for p in P:
        mm=re.search(r'(IIP|[Cc]hỉ số sản xuất (toàn ngành )?công nghiệp)[^.%]{0,40}?quý (IV|III|II|I)\b[^%]{0,40}?(tăng|giảm)\s*(\d+(?:,\d+)?)\s*%\s*so với cùng kỳ',p)
        if mm: r['iip_q_yoy']=num(mm.group(5))*(1 if mm.group(4)=='tăng' else -1); break
        mm=re.search(r'[Qq]uý (IV|III|II|I)(?:/\d{4}| năm \d{4}| năm nay)?,?\s*(?:chỉ số sản xuất (?:toàn ngành )?công nghiệp|IIP)[^%]{0,40}?(tăng|giảm)\s*(\d+(?:,\d+)?)\s*%',p)
        if mm: r['iip_q_yoy']=num(mm.group(3))*(1 if mm.group(2)=='tăng' else -1); break
    o=grab(r'Tổng mức (bán lẻ hàng hóa|hàng hóa bán lẻ) và doanh thu dịch vụ tiêu dùng.{0,60}tháng (\d|Một|Hai|Ba|Tư|Năm|Sáu|Bảy|Tám|Chín|Mười)','nghìn tỷ'); r['retail_yoy']=o.get('yoy'); r['retail_bn']=o.get('lvl')
    o=grab(r'^[\+\–\-\s]*(Kim ngạch )?[Xx]uất khẩu hàng h[oó]a (tháng|trong tháng)|^[\+\–\-\s]*Kim ngạch hàng hóa xuất khẩu tháng','tỷ USD'); r['exp_yoy']=o.get('yoy'); r['exp_usd_bn']=o.get('lvl')
    o=grab(r'^[\+\–\-\s]*(Kim ngạch )?[Nn]hập khẩu hàng h[oó]a (tháng|trong tháng|đạt|ước)|^[\+\–\-\s]*Kim ngạch hàng hóa nhập khẩu tháng','tỷ USD'); r['imp_yoy']=o.get('yoy'); r['imp_usd_bn']=o.get('lvl')
    o=grab(r'(CPI|[Cc]hỉ số giá tiêu dùng)( bình quân)? tháng','',None); 
    for p in P:
        if re.search(r'(CPI|[Cc]hỉ số giá tiêu dùng \(CPI\)) tháng',p):
            s=p.split('bình quân')[0]; r['cpi_yoy_text']=yoy_in(s)
            if r['cpi_yoy_text'] is not None: break
    for p in P:
        i=p.find('ạm phát cơ bản tháng')
        if i>=0:
            seg=re.split(r'bình quân|Bình quân',p[i:])[0]; v_=yoy_in(seg)
            if v_ is not None: r['core_yoy']=v_; break
    for p in P:
        mm=re.search(r'[Vv]ốn đầu tư trực tiếp nước ngoài thực hiện[^.]{0,120}?ước (?:tính )?đạt\s*([\d\.]+(?:,\d+)?)\s*tỷ USD',p)
        if mm: r['fdi_disb_ytd_usd_bn']=num(mm.group(1)); break
    rows.append(r)
    # GDP vintages
    for p in P:
        if not re.search(r'GDP|Tổng sản phẩm trong nước',p): continue
        s=re.split(r'Trong đó|trong đó|Trong mức tăng|Trong toàn nền|Xét về|Về sử dụng|Trên góc độ',p)[0]
        s=re.sub(r'\[\d+\]','',s)
        if not re.search(r'GDP',s) and 'Tổng sản phẩm' not in s: continue
        found=[]
        # A: "quý X/YYYY ... tăng Z%" or "quý X năm YYYY" or "Quý X tăng Z%"
        for mm in re.finditer(r'[Qq]uý (IV|III|II|I)(?:\s*(?:/|năm)\s*(20\d\d))?(?:\s*(?:ước tính|ước|đạt|năm nay))*[^%;()]{0,60}?(tăng|giảm)\s*(?:khá cao ở mức|ở mức|khá|cao|mạnh)?\s*(\d+(?:,\d+)?)\s*%',s):
            gap=mm.group(0)
            if re.search(r'khu vực|ngành',gap): continue
            yy=int(mm.group(2)) if mm.group(2) else y
            found.append((yy,QN[mm.group(1)],num(mm.group(4))*(1 if mm.group(3)=='tăng' else -1)))
        # B: "Z% của quý X(/YYYY)"
        for mm in re.finditer(r'(\d+(?:,\d+)?)\s*%\s*(?:của|ở)\s*[Qq]uý (IV|III|II|I)\b(?:\s*(?:/|năm)\s*(20\d\d))?',s):
            yy=int(mm.group(3)) if mm.group(3) else y
            found.append((yy,QN[mm.group(2)],num(mm.group(1))))
        for yy,q,val in found:
            vint.append({'quarter':f'{yy}Q{q}','release_date':pub,'gdp_yoy':val,'report_ref':f'{y}-{m:02d}','url':u})
        if found: break
mon=pd.DataFrame(rows).sort_values('ref_month').drop_duplicates('ref_month',keep='last')
vin=pd.DataFrame(vint).drop_duplicates(['quarter','release_date']).sort_values(['quarter','release_date'])
mon.to_csv('/home/user/nc/raw/nso_monthly_parsed.csv',index=False); vin.to_csv('/home/user/nc/raw/nso_gdp_vintages.csv',index=False)
print(mon.drop(columns=['url']).to_string()); print(vin.drop(columns=['url']).to_string())
