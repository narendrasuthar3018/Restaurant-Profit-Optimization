"""Restaurant Profit Optimization System â€” complete requirement-aligned dashboard."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from data_processing import process_data,get_data_summary,TARGET_COLUMN,PROFIT_COLUMNS
from model_training import train_models,get_feature_importance
from optimization import (create_scenario,predict_scenario_profit,predict_interval,optimize_channel_mix,commission_sensitivity,delivery_cost_sensitivity,break_even_commission_rate,self_delivery_threshold,calculate_required_kpis,generate_recommendations)

BASE_DIR=Path(__file__).resolve().parent
st.set_page_config(page_title='Restaurant Profit Optimization',page_icon='ðŸ½ï¸',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem}.dashboard-title{font-size:2rem;line-height:1.5;padding:.25rem 0;color:#172554;font-weight:750;display:block;overflow:visible}.stMetric{background:#fff;border:1px solid #e2e8f0;padding:12px;border-radius:10px}</style>''',unsafe_allow_html=True)
st.markdown('<div class="dashboard-title">Restaurant Profit Optimization</div>',unsafe_allow_html=True)
st.caption('Predictive Modeling and Profit Optimization for Multi-Channel Restaurant Operations | Unified Mentor | SkyCity Auckland Restaurants & Bars')
st.divider()

@st.cache_data(show_spinner=False)
def load_data_cached(): return process_data()
@st.cache_resource(show_spinner=False)
def train_cached(features,target,processed): return train_models(features,target,processed)
try:
    with st.spinner('Loading and preparing restaurant data...'): data,X,y=load_data_cached()
    with st.spinner('Training predictive models for all required targets...'): trained=train_cached(X,y,data)
except Exception as e:
    st.error(f'Project initialization failed: {e}')
    st.info('Confirm restaurant_operations.csv is saved in the data folder and matches the provided dataset schema.')
    st.stop()
model=trained['best_model']; model_name=trained['best_model_name']; summary=get_data_summary(data)

pages=['Executive Overview','Profit Prediction','Scenario Simulator','Channel Optimization','Sensitivity Analysis','Model Performance','Feature Importance','Business KPIs & Thresholds']
page=st.sidebar.radio('Dashboard Navigation',pages)
st.sidebar.divider(); st.sidebar.metric('Dataset records',summary['total_records']); st.sidebar.metric('Best model',model_name)
idx=st.sidebar.selectbox('Reference restaurant record',data.index,format_func=lambda i:f"{data.loc[i,'RestaurantName'] if 'RestaurantName' in data else 'Restaurant'} â€” ID {data.loc[i,'RestaurantID']}")
base=X.loc[[idx]]
def money(v): return f"NZ$ {v:,.2f}"
def current_params():
    r=data.loc[idx]
    shares=np.array([r['InStoreOrders'],r['UberEatsOrders'],r['DoorDashOrders'],r['SelfDeliveryOrders']],dtype=float)
    shares=shares/shares.sum()
    return create_scenario(InStoreShare=float(shares[0]),UE_share=float(shares[1]),DD_share=float(shares[2]),SD_share=float(shares[3]),CommissionRate=float(r['CommissionRate']),DeliveryCostPerOrder=float(r['DeliveryCostPerOrder']),DeliveryRadiusKM=float(r['DeliveryRadiusKM']),GrowthFactor=float(r['GrowthFactor']))

if page=='Executive Overview':
    st.subheader('Executive Overview')
    a,b,c,d=st.columns(4); a.metric('Restaurants / records',f"{summary['total_restaurants']:,} / {summary['total_records']:,}"); b.metric('Average monthly net profit',money(summary['average_monthly_profit'])); c.metric('Average monthly orders',f"{summary['average_monthly_orders']:,.0f}"); d.metric('Selected model',model_name)
    c1,c2=st.columns(2)
    with c1: st.plotly_chart(px.histogram(data,x=TARGET_COLUMN,nbins=35,title='Monthly Net Profit Distribution'),use_container_width=True)
    with c2: st.plotly_chart(px.bar(data.groupby('Segment',as_index=False)[TARGET_COLUMN].mean(),x='Segment',y=TARGET_COLUMN,title='Average Profit by Segment'),use_container_width=True)
    ch=data[PROFIT_COLUMNS].sum().rename(index=dict(zip(PROFIT_COLUMNS,['In-Store','Uber Eats','DoorDash','Self-Delivery']))).rename_axis('Channel').reset_index(name='NetProfit')
    st.plotly_chart(px.bar(ch,x='Channel',y='NetProfit',title='Total Channel-Level Net Profit'),use_container_width=True)
    st.info('The dataset is observational/cross-sectional. Predictions support scenario-based decision analysis; they are not a time-series forecast or causal guarantee.')
elif page=='Profit Prediction':
    st.subheader('Restaurant Profit Prediction')
    pred=float(model.predict(base)[0]); lo=pred+trained['lower_residual']; hi=pred+trained['upper_residual']
    a,b,c=st.columns(3); a.metric('Predicted Monthly Net Profit',money(pred)); b.metric('Empirical 90% lower estimate',money(lo)); c.metric('Empirical 90% upper estimate',money(hi))
    st.caption('Prediction interval uses the held-out test residual 5thâ€“95th percentiles. It is an empirical uncertainty band, not a guaranteed confidence interval.')
    st.subheader('Additional Predictive Targets')
    metrics=trained.get('target_metrics',{})
    if metrics:
        st.dataframe(pd.DataFrame.from_dict(metrics,orient='index').rename_axis('Target').reset_index(),use_container_width=True)
        target_name=st.selectbox('Select target for individual prediction',list(trained['target_models']))
        item=trained['target_models'][target_name]; value=float(item['best_model'].predict(base)[0]); st.metric(f'Predicted {target_name}',money(value) if 'Profit' in target_name else f'{value:.4f}')
    else: st.warning('Secondary target models could not be trained on the available valid rows.')
    st.subheader('Selected Restaurant Operations'); st.dataframe(data.loc[[idx]],use_container_width=True)
elif page=='Scenario Simulator':
    st.subheader('Business Scenario Simulator'); p=current_params()
    a,b=st.columns(2)
    with a:
        st.markdown('**Channel allocation**'); inst=st.slider('In-store share',0.0,1.0,float(p['InStoreShare']),.01); ue=st.slider('Uber Eats share',0.0,1.0,float(p['UE_share']),.01); dd=st.slider('DoorDash share',0.0,1.0,float(p['DD_share']),.01); sd=1-inst-ue-dd
        if sd<0: st.error('In-store + Uber Eats + DoorDash shares exceed 100%. Reduce one or more values.'); st.stop()
        st.metric('Self-delivery share (remaining)',f'{sd:.1%}')
    with b:
        commission=st.slider('Commission rate',0.0,.60,float(p['CommissionRate']),.01); cost=st.slider('Delivery cost per order (NZ$)',0.0,12.0,float(p['DeliveryCostPerOrder']),.1); radius=st.slider('Delivery radius (km)',1.0,25.0,float(p['DeliveryRadiusKM']),.5); growth=st.slider('Growth factor',.80,1.30,float(p['GrowthFactor']),.01)
    scenario=create_scenario(InStoreShare=inst,UE_share=ue,DD_share=dd,SD_share=sd,CommissionRate=commission,DeliveryCostPerOrder=cost,DeliveryRadiusKM=radius,GrowthFactor=growth)
    interval=predict_interval(model,scenario,base,trained['lower_residual'],trained['upper_residual']); st.metric('Scenario predicted monthly profit',money(interval['prediction'])); st.write(f"Empirical 90% range: {money(interval['lower_90'])} to {money(interval['upper_90'])}")
    risk=(commission*ue)+(cost*sd/max(float(data.loc[idx,'AOV']),1)); st.metric('Scenario cost-risk indicator',f'{risk:.3f}',help='Composite exposure index based on aggregator commission exposure and self-delivery cost relative to AOV; higher indicates greater cost pressure.')
elif page=='Channel Optimization':
    st.subheader('Profit-Maximizing Channel Mix'); p=current_params()
    try: result=optimize_channel_mix(model,base,p['CommissionRate'],p['DeliveryCostPerOrder'],p['DeliveryRadiusKM'],p['GrowthFactor'],base_parameters=p)
    except Exception as e: st.error(str(e)); st.stop()
    baseline=predict_scenario_profit(model,p,base); uplift=(result['PredictedProfit']-baseline)/abs(baseline)*100 if baseline else 0
    a,b=st.columns(2); a.metric('Baseline predicted profit',money(baseline)); b.metric('Optimized predicted profit',money(result['PredictedProfit']),f'{uplift:.2f}% uplift')
    mix=pd.DataFrame({'Channel':['In-store','Uber Eats','DoorDash','Self-delivery'],'Optimized share':[result[k] for k in ['InStoreShare','UE_share','DD_share','SD_share']]})
    st.plotly_chart(px.bar(mix,x='Channel',y='Optimized share',title='Recommended Channel Allocation'),use_container_width=True); st.dataframe(mix,use_container_width=True)
    for rec in generate_recommendations(baseline,result,p['CommissionRate'],p['DeliveryCostPerOrder']): st.write('â€¢ '+rec)
    st.caption('Optimization is constrained to non-negative channel shares summing to 100%. It is a model-based recommendation, not a guaranteed real-world optimum.')
elif page=='Sensitivity Analysis':
    st.subheader('Cost Sensitivity Analysis'); p=current_params()
    cs=commission_sensitivity(model,base,base_parameters=p); ds=delivery_cost_sensitivity(model,base,base_parameters=p)
    a,b=st.columns(2)
    with a: st.plotly_chart(px.line(cs,x='CommissionRate',y='PredictedProfit',markers=True,title='Profit Sensitivity to Commission Rate'),use_container_width=True)
    with b: st.plotly_chart(px.line(ds,x='DeliveryCostPerOrder',y='PredictedProfit',markers=True,title='Profit Sensitivity to Self-Delivery Cost'),use_container_width=True)
    st.dataframe(cs,use_container_width=True); st.dataframe(ds,use_container_width=True)
elif page=='Model Performance':
    st.subheader('Model Evaluation'); result=pd.DataFrame.from_dict(trained['results'],orient='index').rename_axis('Model').reset_index(); st.dataframe(result,use_container_width=True)
    st.plotly_chart(px.bar(result,x='Model',y='RMSE',title='Model RMSE Comparison'),use_container_width=True)
    st.plotly_chart(px.scatter(x=trained['y_test'],y=trained['predictions'][model_name],labels={'x':'Actual Net Profit','y':'Predicted Net Profit'},title='Actual vs Predicted Profit'),use_container_width=True)
    st.subheader('Channel and Secondary Target Model Metrics'); st.dataframe(pd.DataFrame.from_dict(trained.get('target_metrics',{}),orient='index').rename_axis('Target').reset_index(),use_container_width=True)
elif page=='Feature Importance':
    st.subheader('Feature Importance'); imp=get_feature_importance(model)
    if imp.empty: st.info('Selected best model is Linear Regression; tree-based feature importance is not available for this model.')
    else: st.plotly_chart(px.bar(imp.head(20).sort_values('Importance'),x='Importance',y='Feature',orientation='h',title='Top 20 Predictive Features'),use_container_width=True); st.dataframe(imp,use_container_width=True)
elif page=='Business KPIs & Thresholds':
    st.subheader('Required Business KPIs and Decision Thresholds'); p=current_params()
    try: opt=optimize_channel_mix(model,base,p['CommissionRate'],p['DeliveryCostPerOrder'],p['DeliveryRadiusKM'],p['GrowthFactor'],base_parameters=p)
    except Exception as e: st.error(str(e)); st.stop()
    kpis=calculate_required_kpis(model,base,opt,p); be=break_even_commission_rate(model,base,p); sdth=self_delivery_threshold(model,base,p)
    a,b,c,d=st.columns(4)
    a.metric('Predicted Net Profit',money(kpis['Predicted Net Profit'])); b.metric('Profit Sensitivity Index',f"{kpis['Profit Sensitivity Index']:.4f}"); c.metric('Channel Mix Efficiency Score',f"{kpis['Channel Mix Efficiency Score']:.2f}"); d.metric('Optimization Uplift',f"{kpis['Optimization Uplift (%)']:.2f}%")
    e,f,g=st.columns(3); e.metric('Break-even commission rate',f"{be['break_even_commission_rate']:.1%}" if be['break_even_commission_rate'] is not None else 'Not reached in tested range'); f.metric('Safe commission ceiling (95% profit floor)',f"{be['safe_commission_ceiling']:.1%}"); g.metric('Maximum tolerable self-delivery cost',f"NZ$ {sdth['maximum_tolerable_delivery_cost']:.2f}/order")
    st.plotly_chart(px.line(be['commission_curve'],x='CommissionRate',y='PredictedProfit',title='Commission Operating Range'),use_container_width=True)
    st.plotly_chart(px.line(sdth['curve'],x='DeliveryCostPerOrder',y='PredictedProfit',title='Self-Delivery Investment Cost Threshold'),use_container_width=True)
    st.caption('Definitions: Profit Sensitivity Index = commission exposure plus delivery-cost exposure scaled by AOV; Channel Mix Efficiency Score = selected-mix predicted profit as a percentage of optimized predicted profit; break-even commission rate = interpolated rate where modelled monthly profit crosses zero; safe commission ceiling = highest tested commission retaining at least 95% of zero-commission modelled profit; delivery-cost threshold = highest tested per-order cost retaining at least 95% of zero-cost modelled profit. Thresholds are model-derived screening estimates, not contractual or causal guarantees.')

st.divider(); st.caption('Predictive decision-support tool | Results depend on the supplied historical dataset and model assumptions.')
# ==================== END OF FILE ====================

