"""Dataset-level tests, hop sensitivity and int8 lead for the paper feedback (findings 17)."""
import csv,numpy as np,itertools
from scipy import stats
P='/Users/maxburzer/projects/NanoHAR/figures/results.csv'
R=list(csv.DictReader(open(P)))
ms=list(dict.fromkeys(r['model'] for r in R)); ds=list(dict.fromkeys(r['dataset'] for r in R))
print(ms)
g=lambda k:{(r['model'],r['dataset']):float(r[k]) if r[k] not in('','nan') else np.nan for r in R}
f1=g('f1');lat=g('latency_tflm');sd=g('f1_sd')
full=[m for m in ms if 'full_mix' in m][0]; base=['liteway-light','liteway','tinierhar','mlp-har','tinyhar','cnn-har','random-forest']
pt={(r['model'],r['dataset']):float(r['f1_int8']) if r['f1_int8'] not in('','nan') else np.nan for r in csv.DictReader(open('mcu/results/ptq.csv'))}
print('ptq models',set(k[0] for k in pt))
rng=np.random.default_rng(0)
def holm(p):
    o=np.argsort(p);out=np.empty(len(p));m=0
    for i,j in enumerate(o): m=max(m,(len(p)-i)*p[j]);out[j]=min(1,m)
    return out
def run(T,name,bs,D):
    print('==',name,len(D),'datasets')
    X=np.array([[T.get((m,d),np.nan) for d in D] for m in [full]+bs])
    rk=np.mean([stats.rankdata(-X[:,j]) for j in range(len(D))],0)
    k,N=X.shape
    print('Friedman',stats.friedmanchisquare(*X)); 
    print('CD',stats.studentized_range.ppf(.95,k,1e6)/np.sqrt(2)*np.sqrt(k*(k+1)/6/N))
    ps=[stats.wilcoxon(X[0]-X[i+1]).pvalue for i in range(len(bs))]; h=holm(np.array(ps))
    print('%-15s %.2f rank %.2f'%('MicroHAR',X[0].mean(),rk[0]))
    for i,b in enumerate(bs):
        dd=X[0]-X[i+1]; bt=rng.choice(dd,(20000,N)).mean(1)
        print('%-15s %.2f rank %.2f d=%+.2f med %+.2f W/L %d/%d CI[%.2f,%.2f] p=%.3f holm=%.3f'%(b,X[i+1].mean(),rk[i+1],dd.mean(),np.median(dd),(dd>0).sum(),(dd<0).sum(),*np.percentile(bt,[2.5,97.5]),ps[i],h[i]))
run(f1,'float',base,ds)
run(pt,'int8 complete',['liteway-light','liteway','mlp-har','cnn-har','random-forest'],ds)
run(pt,'int8 w/o UTD',['liteway-light','cnn-har','tinierhar','random-forest'],[d for d in ds if d!='utd_mhad'])
print('== latency Wilcoxon on fits'); 
for b in base:
    r=np.array([lat[b,d]/lat[full,d] for d in ds]);r=r[~np.isnan(r)];print(b,len(r),'gm',round(np.exp(np.log(r).mean()),2),round(r.min(),2),round(r.max(),2),stats.wilcoxon(np.log(r)).pvalue)
print('== budget sensitivity (n meeting)')
for B in [300,500,750,1000,1500,3000]:
    print(B,{m[:22]:sum(lat[m,d]<=B for d in ds) for m in [full]+base})
print('== duty cycle at 1.5 s'); 
for m in [full,'liteway-light','tinierhar']: 
    v=np.array([lat[m,d]/15 for d in ds]);print(m,np.nanmin(v).round(1),np.nanmedian(v).round(1),np.nanmax(v).round(1))
print('== int8 on fitting datasets: delta of MicroHAR')
for b in base:
    D=[d for d in ds if not np.isnan(lat[b,d]) and not np.isnan(pt.get((b,d),np.nan))]
    print(b,len(D),'int8',round(np.mean([pt[full,d]-pt[b,d] for d in D]),2),'float',round(np.mean([f1[full,d]-f1[b,d] for d in D]),2))
