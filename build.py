"""Run from the project root. Synthea R4 patient bundles only."""
import csv,json,os,subprocess,tempfile
from collections import Counter
from pathlib import Path
from datetime import datetime

def timestamp(s):
    d=datetime.fromisoformat(s)
    if d.tzinfo is None: raise ValueError("timezone missing")
    return d

def extract(files,folder):
    qc=Counter()
    seen=set()
    handles=[(folder/f'{k}.csv').open('w') for k in ('people','visits','dx')]
    patients,visits,dx=map(csv.writer,handles)
    for f in files:
        bundle=json.loads(f.read_bytes())
        assert bundle['resourceType']=='Bundle'
        for e in bundle['entry']:
            r=e['resource']
            k=r['resourceType']
            if k not in ('Patient','Encounter','Condition'): continue
            qc[k]+=1
            key=(k,r['id'])
            if key in seen: raise ValueError(f'duplicate resource {key}')
            seen.add(key)
            if k=='Patient':
                patients.writerow([r['id'],r['birthDate'],r.get('deceasedDateTime')])
                continue
            pid=r['subject']['reference'].split('/')[-1].removeprefix('urn:uuid:')
            if k=='Encounter':
                if r['status']!='finished': qc['not_finished']+=1;continue
                a,b=(r['period'].get(x) for x in ('start','end'))
                if not a or not b: qc['missing_period']+=1;continue
                if timestamp(b)<timestamp(a): qc['reversed_period']+=1;continue
                visits.writerow([r['id'],pid,r['class']['code'],a,b])
                qc[r['class']['code']]+=1
            else:
                if not r.get('recordedDate'): qc['unknown_record_date']+=1;continue
                known=max(timestamp(r[t]) for t in ['recordedDate','onsetDateTime'] if r.get(t))
                for c in r['code']['coding']:
                    if c['system']=='http://snomed.info/sct':
                        dx.writerow([pid,c['code'],known])
    for h in handles:h.close()
    return dict(qc)

def execute(folder):
    import pgserver
    binpath=Path(pgserver.__file__).parent/'pginstall/bin'
    db=folder/'db'
    subprocess.run([binpath/'initdb','-D',db,'-E','UTF8','--locale=C','-A','trust'],check=True,stdout=subprocess.DEVNULL)
    def path(k):return str(folder/f'{k}.csv').replace("'","''")
    load='\n'.join(f"COPY {k} FROM '{path(k)}' CSV;" for k in ['people','visits','dx'])
    sql=Path('cohort.sql').read_text().replace('-- LOAD',load)
    sql+=f"\nCOPY cohort TO '{path('cohort')}' CSV HEADER;\n\n"
    r=subprocess.run([binpath/'postgres','--single','-D',db,'-j','postgres'],input=sql,text=True,capture_output=True)
    if r.returncode or 'ERROR:' in r.stderr or 'FATAL:' in r.stderr: raise RuntimeError(r.stderr[:1300])

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d).resolve()
        qc=extract(sorted(Path('data/fhir').glob('*.json')),folder)
        if not qc:raise SystemExit('Generate Synthea data first')
        execute(folder)
        Path('cohort.csv').write_bytes((folder/'cohort.csv').read_bytes())
        Path('qc.json').write_text(json.dumps(qc,indent=2))
        print(qc)
