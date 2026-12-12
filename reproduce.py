"""Verify the registered study or regenerate the paper data and figures."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis import evidence, crosscheck, interval_audit, paper_tables

DATA = ROOT / 'data'
REG = 'ee473d04a62bf469f4869e0e3c886b18b15fe3e9e2a5b6ad64c1bc28a396ab57'
RUN = '09c50e9c5141fafa66e6c31be848718e331deaad1eaf49f33153b6a44d3eeab2'
INPUT = '8a949b88dbd681f19e3ba70da40ca5931042fc48a19db05219a6a75722b1dc85'

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def unpack(source, digest, dest):
    check(sha(source)==digest, f'Archive digest mismatch: {source.name}')
    with ZipFile(source) as z:
        names=z.namelist()
        check(len(names)==len(set(p.lower() for p in names)) and
              all('..' not in p.split('/') and not p.startswith('/') and '\\' not in p and ':' not in p
                  for p in names) and z.testzip() is None,'Invalid archive')
        z.extractall(dest)

def check_inputs(source, work):
    unpack(source, INPUT, work)
    for rock,record in read(ROOT/'solver/sources.json').items():
        check(sha(work/'data/sources'/(rock+'.7z'))==record['archive_sha256'],rock)
    for key,record in read(DATA/'origin.json')['reference_inputs'].items():
        check(sha(work/'data/references'/(key+'.npy'))==record['vector_sha256'],key)
    check(sha(work/'ATTRIBUTION.md')==sha(DATA/'ATTRIBUTION.md'),'Missing attribution')
    print('Verified nine original image archives and 27 reference vectors.')

def reproduce(output=None, inputs=None, figures=True):
    check(sha(DATA/'registration.json')==REG,'Wrong study')
    with tempfile.TemporaryDirectory(prefix='outlet-') as t:
        work=Path(t)
        if inputs:
            check_inputs(inputs, work/'optional')
        run=work/'campaign'
        unpack(DATA/'measurements.zip',RUN,run)
        for name in ('registration.json','replayed.json'):
            shutil.copyfile(DATA/name,run/name)
        evidence.verify(run)
        results=work/'tables'
        evidence.export(run,results)
        check({p.name:sha(p) for p in results.iterdir()}==
              {p.name:sha(p) for p in (ROOT/'tables').iterdir() if p.suffix in ('.json','.csv')},
              'The regenerated tables differ from the archived results')
        check(crosscheck.audit(run,results)==read(DATA/'audit.json'),'Independent audit failed')
        check(interval_audit.audit(run,results)==read(DATA/'intervals.json'),'Interval audit failed')
        diag=paper_tables.diagnostics(run,results)
        tex=paper_tables.paper_tables(run,results)
        check(hashlib.sha256(tex.encode()).hexdigest()=='bad02a068b491046cefb2855c1bb31f117dc9d4c54cdeed81f7da61df9c0fda8',
              'Manuscript table data mismatch')
        formal=ROOT/'formal'
        log=(formal/'audit.txt').read_text(encoding='utf8')
        for name in ('WallFluxCertificate.lean','Audit.lean','lean-toolchain','audit.py'):
            check(name+' SHA256 '+sha(formal/name) in log, 'Lean provenance: '+name)
        check(log.count('depends on axioms:')==9 and 'sorryAx' not in log and
              'Inspected 9 declarations' in log, 'Proof log incomplete')
        print('PASS: six CSVs, summary, time ratios and bound comparison, first passes, ratio intervals and proof log.')
        print('Paired time changes:',{k:round(v['median_change_pct'],2) for k,v in diag['pairs'].items()})
        print('Matched primal groups:',diag['matching_groups'],'Norm-ball multiples:',diag['norm_ball_budget_range'])
        if output is not None:
            if output.exists():
                raise FileExistsError('Choose a new output directory: '+str(output))
            if figures:
                os.environ.setdefault('MPLBACKEND','Agg')
                os.environ.setdefault('MPLCONFIGDIR',str(work/'mpl'))
                from analysis.figures import render
                render(results,results/'figures')
            (results/'tables.tex').write_text(tex,encoding='utf8',newline='\n')
            (results/'diagnostics.json').write_text(json.dumps(diag,indent=2,allow_nan=False)+'\n',
                                                    encoding='utf8',newline='\n')
            shutil.copytree(results,output)
            print('Wrote',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--verify',action='store_true',help='Audit the included measurements without a new solve')
    action.add_argument('--output',type=Path,help='Verify and regenerate into a new directory')
    p.add_argument('--tables-only',action='store_true',help='Skip plotting for a standard-library rebuild')
    p.add_argument('--inputs',type=Path,help='Also verify the optional sandstone-inputs.zip release asset')
    a=p.parse_args()
    reproduce(a.output,a.inputs,not a.tables_only)
