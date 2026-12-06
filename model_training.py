"""Leakage-aware model training for all required profit targets."""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

BASE_DIR=Path(__file__).resolve().parent; MODEL_DIR=BASE_DIR/'models'; OUTPUT_DIR=BASE_DIR/'outputs'
MODEL_DIR.mkdir(exist_ok=True); OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE=42; TEST_SIZE=.20
CHANNEL_TARGETS=['InStoreNetProfit','UberEatsNetProfit','DoorDashNetProfit','SelfDeliveryNetProfit']
ALL_TARGETS=['TotalMonthlyNetProfit','NetProfitPerOrder','ChannelLevelMargin','InStoreMargin','UberEatsMargin','DoorDashMargin','SelfDeliveryMargin',*CHANNEL_TARGETS]

def get_models():
    return {'Linear Regression':LinearRegression(),'Random Forest':RandomForestRegressor(n_estimators=160,max_depth=12,min_samples_leaf=2,random_state=RANDOM_STATE,n_jobs=-1),'Gradient Boosting':GradientBoostingRegressor(n_estimators=120,learning_rate=.05,max_depth=2,loss='huber',random_state=RANDOM_STATE)}

def create_preprocessor(features):
    nums=features.select_dtypes(include=np.number).columns.tolist(); cats=features.select_dtypes(exclude=np.number).columns.tolist()
    transformers=[]
    if nums: transformers.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),nums))
    if cats: transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cats))
    return ColumnTransformer(transformers,remainder='drop')

def evaluate_model(actual,predicted):
    return {'RMSE':round(float(np.sqrt(mean_squared_error(actual,predicted))),2),'MAE':round(float(mean_absolute_error(actual,predicted)),2),'R2':round(float(r2_score(actual,predicted)),4)}

def _fit_one(features,target):
    valid=target.notna() & np.isfinite(target)
    X=features.loc[valid].copy(); y=target.loc[valid].copy()
    if len(X)<20: raise ValueError('At least 20 valid records are required for train/test evaluation.')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE)
    results={}; models={}; preds={}
    for name,est in get_models().items():
        pipe=Pipeline([('preprocessor',create_preprocessor(Xtr)),('regressor',est)])
        pipe.fit(Xtr,ytr); p=pipe.predict(Xte)
        results[name]=evaluate_model(yte,p); models[name]=pipe; preds[name]=p
    best=min(results,key=lambda k:results[k]['RMSE'])
    residual=np.asarray(yte)-np.asarray(preds[best])
    # Empirical central 90% residual interval; a practical interval, not a guarantee.
    qlo,qhi=np.quantile(residual,[.05,.95])
    return {'best_model':models[best],'best_model_name':best,'results':results,'predictions':preds,'X_test':Xte,'y_test':yte,'trained_models':models,'lower_residual':float(qlo),'upper_residual':float(qhi)}

def train_models(features,target,processed_data=None):
    """Train total profit and all secondary/channel target models."""
    main=_fit_one(features,target)
    main['target_models']={}; main['target_metrics']={}
    if processed_data is not None:
        target_features=features
        for name in ALL_TARGETS:
            if name=='TotalMonthlyNetProfit' or name not in processed_data: continue
            try:
                fitted=_fit_one(target_features,processed_data.loc[target_features.index,name])
                main['target_models'][name]=fitted
                main['target_metrics'][name]={'best_model':fitted['best_model_name'],**fitted['results'][fitted['best_model_name']]}
            except ValueError: continue
    save_model(main['best_model'],main['best_model_name'])
    save_evaluation_results(main['results'])
    return main

def save_model(model,model_name):
    joblib.dump(model,MODEL_DIR/'best_model.joblib'); joblib.dump({'model_name':model_name,'target':'TotalMonthlyNetProfit'},MODEL_DIR/'model_metadata.joblib'); return MODEL_DIR/'best_model.joblib'
def load_model(): return joblib.load(MODEL_DIR/'best_model.joblib')
def get_feature_importance(model):
    reg=model.named_steps['regressor']; prep=model.named_steps['preprocessor']
    if not hasattr(reg,'feature_importances_'): return pd.DataFrame(columns=['Feature','Importance'])
    return pd.DataFrame({'Feature':prep.get_feature_names_out(),'Importance':reg.feature_importances_}).sort_values('Importance',ascending=False).reset_index(drop=True)
def save_evaluation_results(results):
    df=pd.DataFrame.from_dict(results,orient='index'); df.index.name='Model'; df.to_csv(OUTPUT_DIR/'model_evaluation.csv'); return df
# ==================== END OF FILE ====================
