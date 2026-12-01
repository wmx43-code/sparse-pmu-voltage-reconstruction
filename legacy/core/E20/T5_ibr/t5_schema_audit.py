"""Read-only runtime-schema audit of legacy IBR generator arguments. No trajectories."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import scipy
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
RUNTIME=Path('F:/claude1/tmp/review4/runtime')
sys.path.append(str(RUNTIME))
import andes
andes.config_logger(stream_level=40,file=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'schema_run_001')
    out=ap.parse_args().out.resolve()
    if not out.is_relative_to(HERE) or out==HERE:raise ValueError('New T5 subdirectory required')
    out.mkdir(parents=True,exist_ok=False)
    s=andes.System(no_undill=True,no_output=True,default_config=True)
    keys=['imax','kp1','ki1','kp2','ki2','Tp','Tq']
    sources={name:hashlib.sha256((RUNTIME/name).read_bytes()).hexdigest() for name in
             ['andes/models/renewable/regcv1.py','andes/models/measurement/pll.py',
              'andes/models/renewable/reeca1.py','andes/core/model/modeldata.py']}
    record={'andes_version':andes.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
            'REGCV1_parameters':list(s.REGCV1.params),
            'old_REGCV1_unsupported_keys':sorted(set(keys)-set(s.REGCV1.params)),
            'REECA1_unit_properties':{k:s.REECA1.params[k].property for k in ('Imax','PMAX','Ip1','Iq1')},
            'PLL1_parameters':list(s.PLL1.params),'PLL2_parameters':list(s.PLL2.params),
            'read_only_source_hashes':sources,'trajectories_run':False,
            'scope':'Current existing runtime; not a reconstructed historical environment claim'}
    (out/'runtime_schema.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    print('unsupported old REGCV1 keys:',record['old_REGCV1_unsupported_keys'])
    print('REECA1 PMAX power flag:',record['REECA1_unit_properties']['PMAX']['power'])
    print('REECA1 Imax current flag:',record['REECA1_unit_properties']['Imax']['current'])

if __name__=='__main__':main()
