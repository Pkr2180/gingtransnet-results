from pathlib import Path
import json,re,hashlib
from docx import Document

root=Path('manuscript_bmc')
m=json.loads((root/'build_manifest.json').read_text())
a=Document(root/'GingTransNet_BMC_Oral_Health_Manuscript.docx')
s=Document(root/'Additional_file_1_Supplementary.docx')
def text(d):
    return '\n'.join([p.text for p in d.paragraphs]+[c.text for t in d.tables for r in t.rows for c in r.cells])
at,st=text(a),text(s)
assert not re.search(r'\bStud(?:y|ies)[ -]+[12]\b',at+'\n'+st,re.I)
assert not re.search(r'\{(?:R|F|T|SF|ST):',at+'\n'+st)
body='\n'.join(p.text for p in a.paragraphs).split('\nAdditional file\n')[0]
for kind,key in [('Figure','supp_figures'),('Table','supp_tables')]:
    cited=list(dict.fromkeys(int(n) for n in re.findall(r'\b'+kind+r' S(\d+)',body)))
    captions=[int(re.match(kind+r' S(\d+)\.',p.text).group(1)) for p in s.paragraphs if re.match(kind+r' S(\d+)\.',p.text)]
    expected=list(range(1,len(m[key])+1))
    assert cited==expected,(kind,cited)
    assert captions==expected,(kind,captions)
    print(kind, 'all',len(expected),'items cited in narrative order with matching captions')
assert len(s.tables)==len(m['supp_tables'])==14
for doc,name in [(a,'main'),(s,'supplement')]:
    for t in doc.tables:
        assert t.rows[0]._tr.xpath('./w:trPr/w:tblHeader')
    print(name,'tables',len(doc.tables),'images',len(doc.inline_shapes))
# Numerical table values must survive unchanged. Supplement tables were reordered.
old=Document(root/'revision_backup/GingTransNet_BMC_Oral_Health_Manuscript.docx')
numeric=re.compile(r'(?<![A-Za-z])[-−+]?\d+(?:\.\d+)?')
kept_old=[t for k,t in enumerate(old.tables) if k not in (1,6)]  # Tables 2 and 7 moved to Additional file 1
assert len(kept_old)==6 and len(a.tables)==7  # Table 7 (baselines) is new in v4
for i,(ot,nt) in enumerate(zip(kept_old,a.tables)):
    for j,(orr,nrr) in enumerate(zip(ot.rows,nt.rows)):
        for k,(oc,nc) in enumerate(zip(orr.cells,nrr.cells)):
            if i==5 and (j==0 or k==0): continue
            assert numeric.findall(oc.text)==numeric.findall(nc.text),(i,j,k,oc.text,nc.text)
print('Main numerical table cells preserved')
out=root/'revision_qa'
out.joinpath('revised_main_text.txt').write_text(at,encoding='utf-8')
out.joinpath('revised_supplement_text.txt').write_text(st,encoding='utf-8')
print('Revision checks passed')
