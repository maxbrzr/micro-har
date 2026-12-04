"""Layout asymmetry and time steps after downsampling for the paper feedback (findings 17)."""
import csv,json,math,numpy as np,sys
sys.path.insert(0,'src')
from micro_har import latency
from micro_har.benchmark import DATASETS as A
from micro_har.config import *
cyc={}
for f in('baselines','full'):
    for r in csv.DictReader(open(f'mcu/results/nrf5340_cmsisnn_{f}.csv')): cyc[r['model'],r['dataset'],r['name']]=int(r['median_cycles'])
s=lambda m,ds,ops: sum(cyc[m,ds.id,o.name] for o in ops)/128e3 if all((m,ds.id,o.name) in cyc for o in ops) else float('nan')
E='mcu/tflm_results/main/experiments/'
F='micro-har+full_mix=true,stem1_linear=false'
L=lambda m,d: json.load(open(E+m+'/'+d+'.json'))['mean_ms']
W=[]
for d in A:
    st=min(MAX_STRIDES,max(MIN_STRIDES,round(math.log2(d.T/TARGET_STEPS)))); 
    try: mh=s('microhar_full',d,latency.micro_har_ops(d.T,d.C,d.K,full_mix=True))
    except Exception as e: mh=float('nan');print(e)
    a=s('lwlight',d,latency.liteway_ops(d.T,d.C,d.K,fold=False));b=s('lwlight_fold',d,latency.liteway_ops(d.T,d.C,d.K,fold=True))
    full=L(F,d.id);lw=L('liteway-light',d.id);di=L('micro-har-direct+full_mix=true,stem1_linear=false',d.id)
    W.append([a/b,a/mh,b/mh,lw/full,lw/di,full/mh,(lw-(a-b))/full]);print(d.id,d.T,'strides',st,'left',math.ceil(d.T/2**st),'|',*np.round(W[-1],2), 'kernelms',round(mh,1),round(a,1),round(b,1))
print('gm lw/lwfold, lw/mh, lwfold/mh kernel; tflm lw/mh, lw/mhdirect; mh overhead; lw minus saved kernel/mh')
W=np.array(W);print(np.exp(np.nanmean(np.log(W),0)).round(2),np.nanmin(W,0).round(2),np.nanmax(W,0).round(2))
