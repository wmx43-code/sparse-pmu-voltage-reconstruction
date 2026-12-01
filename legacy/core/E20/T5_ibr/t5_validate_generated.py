"""Validate ONLY newly generated T5 instrumentation artifacts. No model fitting or old data."""
from pathlib import Path
import argparse
import csv
import json
import re
import numpy as np
HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,default=HERE/'generation_run_004')
    ap.add_argument('--out',type=Path,default=HERE/'validation_run_001')
    args=ap.parse_args();run=args.run.resolve();out=args.out.resolve()
    if not run.is_relative_to(HERE) or not out.is_relative_to(HERE) or out==HERE:
        raise ValueError('Only T5 local inputs and new output directory are allowed')
    out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((run/'generation_summary.json').read_text(encoding='utf-8'))
    rows=[]
    for job in summary['jobs']:
        row={k:job[k] for k in ('index','source','level','status')}
        artifact=job.get('artifact') or job.get('partial_artifact')
        row['artifact']=artifact
        if not artifact:
            row['validation']='no trajectory artifact';rows.append(row);continue
        with np.load(run/artifact,allow_pickle=False) as d:
            t,x,y,z=d['raw_t'],d['raw_x'],d['raw_y'],d['raw_z']
            yn,zn=[str(s) for s in d['y_names']],[str(s) for s in d['z_names']]
            assert y.shape[0]==len(t)==x.shape[0]==z.shape[0]
            assert y.shape[1]==len(yn) and z.shape[1]==len(zn)
            assert np.all(np.diff(t)>=0) and np.all(np.isfinite(y)) and np.all(np.isfinite(x))
            assert np.all(np.isfinite(z))
            row['final_time']=float(t[-1]);row['samples']=int(len(t))
            row['min_voltage_50fps']=float(d['V'].min())
            row['flag_columns']=int(z.shape[1])
            names=[name for name in zn if name.startswith('Vcmp_zl ') and 'REECA1' in name]
            row['gfl_vdip_flag_ever']=bool(np.any(z[:,zn.index(names[0])]>0.5)) if len(names)==1 else None
            capcols=[j for j,name in enumerate(zn) if 'REECA1' in name and
                     any(name.startswith(k+' ') for k in ('IpHL_lim_zu','IpHL_lim_zl','IqHL_lim_zu','IqHL_lim_zl'))]
            row['gfl_command_limiter_ever']=bool(np.any(z[:,capcols]>0.5)) if capcols else None
            matches=lambda pred:[j for j,name in enumerate(yn) if pred(name)]
            pp=matches(lambda n:n.startswith('Pe REGCP1 '));qq=matches(lambda n:n.startswith('Qe REGCP1 '))
            vv=matches(lambda n:bool(re.match(r'^v\s+Bus\s+2$',n)))
            if len(pp)==len(qq)==len(vv)==1:
                ci=np.abs(y[:,pp[0]]+1j*y[:,qq[0]])/np.maximum(y[:,vv[0]],1e-9)/2.0
                row['gfl_current_peak_device_pu_raw']=float(ci.max())
            else:
                row['gfl_current_peak_device_pu_raw']=None
                row['current_label_note']='not uniquely matched; do not guess column mapping'
            row['full_window_valid']=bool(job['status']=='completed' and t[-1]>=3.0-1e-8)
            row['validation']='PASS instrumentation shape/finite/time/schema'
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'artifact_checks.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    report={'rows':rows,'n_full_valid':sum(r.get('full_window_valid',False) for r in rows),
            'n_planned':len(rows),'scope':'instrumentation only; not estimator accuracy/LOO/parameter training'}
    (out/'artifact_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
