"""Separate public network Jacobian from retained linear load terms (no event truth)."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_ac import ACReplay
from t4_linear_run import load_hyb

def run(n):
 st,d=load_data(n);h=load_hyb(n,0,0);src=int(d['source_bus'][0]);grid=s1.operating_grid(st,0)[0];ib=list(st['bus_ids']).index(src)
 ac=ACReplay(h,st,0,src,.04/abs(grid.z[ib,ib]*grid.v0[ib]))
 delta=h['J'][np.ix_(ac.rows,ac.cols)]-ac.D0
 nong=np.array([j for j,b in enumerate(st['bus_ids']) if int(b) not in set(map(int,st['gen_bus']))]);mask=np.zeros_like(delta,dtype=bool);mask[np.r_[nong,n+nong]]=True
 # Diagonal load dP/dV and dQ/dV and local angle terms need not equal network Y Jacobian.
 for b in range(n):mask[b,[b,n+b]]=False;mask[n+b,[b,n+b]]=False
 diagP=np.diag(delta[:n,:n])[nong];diagQ=np.diag(delta[n:,:n])[nong]
 rec=dict(grid=n,non_generator_offsite_max=float(np.max(abs(delta[mask]))),retained_nongenerator_dP_dV=diagP.tolist(),retained_nongenerator_dQ_dV=diagQ.tolist(),bus_ids=st['bus_ids'][nong].tolist(),stored_p_load_zip=st['p_load_zip'].tolist(),stored_q_load_zip=st['q_load_zip'].tolist(),Z_load_dP_dV=(2*st['Pload0'][0,nong]/st['V0'][0,nong]).tolist(),Z_load_dQ_dV=(2*st['Qload0'][0,nong]/st['V0'][0,nong]).tolist())
 rec['match_Z_active_max_error']=float(np.max(abs(diagP-2*st['Pload0'][0,nong]/st['V0'][0,nong])))
 rec['match_Z_reactive_max_error']=float(np.max(abs(diagQ-2*st['Qload0'][0,nong]/st['V0'][0,nong])))
 save_json(f'network_load_linearization_{n}.json',rec);print(n,'offsite',rec['non_generator_offsite_max'],'Z-active-error',rec['match_Z_active_max_error'],'Z-reactive-error',rec['match_Z_reactive_max_error'],flush=True)

if __name__=='__main__':
 for n in (14,39,118):run(n)
