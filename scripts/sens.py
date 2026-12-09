import importlib.util, numpy as np, pandas as pd, itertools
spec=importlib.util.spec_from_file_location('tm','3_train_models.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
raw=pd.read_csv('../data/final_dataset.csv').dropna()
df=raw[(raw.year>=2003)&(raw.area_ha>=5000)].reset_index(drop=True);df['year_trend']=df.year-2003
feats=[c for c in df.columns if c.startswith(tm.PREFIXES)]+['year_trend']
def loyo(mk):
    ys,ps=[],[]
    for y in sorted(df.year.unique()):
        tr,te=df[df.year!=y],df[df.year==y];p,_,_=tm.fit_predict(mk,tr,te,feats);ys+=list(te[tm.TARGET]);ps+=list(p)
    return r2_score(ys,ps)
rows=[]
for leaf,n in itertools.product([1,3,5,10],[200,500]):
    rows.append(('RF',f'min_samples_leaf={leaf}, n_estimators={n}',loyo(lambda:RandomForestRegressor(n_estimators=n,min_samples_leaf=leaf,random_state=42,n_jobs=-1))))
for d,lr,n in [(2,0.03,300),(3,0.03,300),(4,0.03,300),(3,0.05,300),(3,0.01,300),(3,0.03,600)]:
    rows.append(('XGB',f'max_depth={d}, lr={lr}, n_estimators={n}',loyo(lambda:XGBRegressor(n_estimators=n,learning_rate=lr,max_depth=d,subsample=.8,colsample_bytree=.8,min_child_weight=5,random_state=42,n_jobs=-1))))
r=pd.DataFrame(rows,columns=['model','setting','LOYO_R2']).round(3);print(r.to_string());r.to_csv('../results/hyperparameter_sensitivity_loyo.csv',index=False)
