"""Data validation, target creation and leakage-safe feature engineering."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'data' / 'restaurant_operations.csv'
TARGET_COLUMN = 'TotalMonthlyNetProfit'
PROFIT_COLUMNS = ['InStoreNetProfit','UberEatsNetProfit','DoorDashNetProfit','SelfDeliveryNetProfit']
REVENUE_COLUMNS = ['InStoreRevenue','UberEatsRevenue','DoorDashRevenue','SelfDeliveryRevenue']
ORDER_COLUMNS = ['InStoreOrders','UberEatsOrders','DoorDashOrders','SelfDeliveryOrders']
REQUIRED_COLUMNS = ['CuisineType','RestaurantID','Segment','Subregion','GrowthFactor','AOV','MonthlyOrders',*ORDER_COLUMNS,'COGSRate','OPEXRate','CommissionRate','DeliveryRadiusKM','DeliveryCostPerOrder',*PROFIT_COLUMNS,*REVENUE_COLUMNS]
NUMERIC_COLUMNS = ['GrowthFactor','AOV','MonthlyOrders',*ORDER_COLUMNS,'COGSRate','OPEXRate','CommissionRate','DeliveryRadiusKM','DeliveryCostPerOrder',*PROFIT_COLUMNS,*REVENUE_COLUMNS,'SD_DeliveryTotalCost']

def load_data(file_path=DATA_PATH):
    path=Path(file_path)
    if not path.exists(): raise FileNotFoundError(f'Dataset not found: {path}')
    data=pd.read_csv(path)
    if data.empty: raise ValueError('Dataset is empty.')
    return data

def validate_data(data):
    missing=[c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing: raise ValueError(f'Required dataset columns missing: {missing}')
    return True

def clean_data(data):
    data=data.copy()
    for c in NUMERIC_COLUMNS:
        if c in data: data[c]=pd.to_numeric(data[c],errors='coerce')
    data=data.replace([np.inf,-np.inf],np.nan)
    critical=['RestaurantID','MonthlyOrders','AOV','GrowthFactor',*ORDER_COLUMNS,*PROFIT_COLUMNS,*REVENUE_COLUMNS]
    data=data.dropna(subset=critical)
    data=data[(data.MonthlyOrders>0)&(data.AOV>0)&(data.GrowthFactor>0)].copy()
    # Remove impossible order totals; small rounding differences are tolerated.
    channel_total=data[ORDER_COLUMNS].sum(axis=1)
    data=data[(channel_total>0)&(np.abs(channel_total-data.MonthlyOrders)<=np.maximum(2,data.MonthlyOrders*0.03))].copy()
    for c in ['CuisineType','Segment','Subregion']:
        data[c]=data[c].fillna('Unknown').astype(str).str.strip().replace('', 'Unknown')
    if data.empty: raise ValueError('No valid rows remain after data validation.')
    return data.reset_index(drop=True)

def create_targets(data):
    data=data.copy()
    data[TARGET_COLUMN]=data[PROFIT_COLUMNS].sum(axis=1)
    data['NetProfitPerOrder']=data[TARGET_COLUMN]/data.MonthlyOrders
    for channel,profit,revenue in zip(['InStore','UberEats','DoorDash','SelfDelivery'],PROFIT_COLUMNS,REVENUE_COLUMNS):
        data[f'{channel}Margin']=data[profit]/data[revenue].replace(0,np.nan)
    total_revenue=data[REVENUE_COLUMNS].sum(axis=1).replace(0,np.nan)
    data['ChannelLevelMargin']=data[TARGET_COLUMN]/total_revenue
    return data

def engineer_features(data):
    data=data.copy()
    share_names=['InStoreShareActual','UberEatsShareActual','DoorDashShareActual','SelfDeliveryShareActual']
    for name,col in zip(share_names,ORDER_COLUMNS): data[name]=data[col]/data.MonthlyOrders
    # Revenue ratios are descriptive engineered predictors. Raw revenue and profit are excluded from ML inputs.
    total_rev=data[REVENUE_COLUMNS].sum(axis=1).replace(0,np.nan)
    for name,col in zip(['InStoreRevenueRatio','UberEatsRevenueRatio','DoorDashRevenueRatio','SelfDeliveryRevenueRatio'],REVENUE_COLUMNS):
        data[name]=data[col]/total_rev
    data['GrowthAdjustedDemand']=data.MonthlyOrders*data.GrowthFactor
    data['TotalOperatingCostRate']=data.COGSRate+data.OPEXRate
    data['CommissionShareInteraction']=data.CommissionRate*data.UberEatsShareActual
    data['DeliveryCostShareInteraction']=data.DeliveryCostPerOrder*data.SelfDeliveryShareActual
    data['CommissionCostRatio']=data.CommissionShareInteraction
    data['SelfDeliveryCostImpact']=data.DeliveryCostShareInteraction
    data['EstimatedMonthlyRevenue']=data.AOV*data.GrowthAdjustedDemand
    data['TotalDeliveryOrders']=data[ORDER_COLUMNS[1:]].sum(axis=1)
    data['AverageDeliveryShare']=data['TotalDeliveryOrders']/data.MonthlyOrders
    # Cost/revenue ratios from known operational costs only.
    if 'SD_DeliveryTotalCost' in data:
        data['SelfDeliveryCostRevenueRatio']=data.SD_DeliveryTotalCost/total_rev
    else: data['SelfDeliveryCostRevenueRatio']=data.DeliveryCostPerOrder*data.SelfDeliveryShareActual/data.AOV
    # Winsorize operational predictors only; never clip profit/revenue targets.
    predictor_cols=['GrowthFactor','AOV','MonthlyOrders','COGSRate','OPEXRate','CommissionRate','DeliveryRadiusKM','DeliveryCostPerOrder','GrowthAdjustedDemand','TotalOperatingCostRate','CommissionCostRatio','SelfDeliveryCostImpact','EstimatedMonthlyRevenue','TotalDeliveryOrders','AverageDeliveryShare']
    for col in predictor_cols:
        if col in data and data[col].notna().sum()>10:
            lo,hi=data[col].quantile([0.01,0.99])
            data[col]=data[col].clip(lo,hi)
    return data.replace([np.inf,-np.inf],np.nan)

LEAKAGE_COLUMNS=PROFIT_COLUMNS+REVENUE_COLUMNS+['TotalMonthlyNetProfit','NetProfitPerOrder','ChannelLevelMargin','InStoreMargin','UberEatsMargin','DoorDashMargin','SelfDeliveryMargin','SD_DeliveryTotalCost','InStoreRevenueRatio','UberEatsRevenueRatio','DoorDashRevenueRatio','SelfDeliveryRevenueRatio','RestaurantID',*ORDER_COLUMNS,'InStoreShare','UE_share','DD_share','SD_share']
def prepare_ml_data(data):
    features=data.drop(columns=[c for c in LEAKAGE_COLUMNS if c in data],errors='ignore').copy()
    target=data[TARGET_COLUMN].copy()
    features=features.replace([np.inf,-np.inf],np.nan)
    return features,target

def process_data(file_path=DATA_PATH):
    data=engineer_features(create_targets(clean_data(load_data(file_path))))
    features,target=prepare_ml_data(data)
    return data,features,target

def get_data_summary(data):
    return {'total_records':len(data),'total_columns':len(data.columns),'total_restaurants':data.RestaurantID.nunique(),'average_monthly_orders':round(data.MonthlyOrders.mean(),2),'average_monthly_profit':round(data[TARGET_COLUMN].mean(),2),'minimum_monthly_profit':round(data[TARGET_COLUMN].min(),2),'maximum_monthly_profit':round(data[TARGET_COLUMN].max(),2),'missing_values':int(data.isna().sum().sum())}
# ==================== END OF FILE ====================
