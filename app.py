import os
from datetime import date
from io import StringIO
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

app = FastAPI(title="Retail Demand Forecasting API")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sales.csv")
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

REQUIRED = {"date", "product", "sales"}
def load_data():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(400, "No sales data found. Upload a CSV or use Load demo data.")
    df = pd.read_csv(DATA_PATH)
    missing = REQUIRED - set(df.columns)
    if missing: raise HTTPException(400, f"Missing columns: {', '.join(sorted(missing))}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    for c in ["promotion", "holiday", "price"]:
        if c not in df: df[c] = 0 if c != "price" else np.nan
    df["promotion"] = pd.to_numeric(df["promotion"], errors="coerce").fillna(0)
    df["holiday"] = pd.to_numeric(df["holiday"], errors="coerce").fillna(0)
    df = df.dropna(subset=["date", "product", "sales"])
    if df.empty: raise HTTPException(400, "The CSV has no valid sales rows.")
    return df

@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html"), encoding="utf-8") as f:
        return f.read()

@app.get("/api/summary")
def summary():
    df = load_data()
    daily = df.groupby("date", as_index=False).sales.sum().sort_values("date")
    return {"rows": len(df), "products": sorted(df["product"].astype(str).unique().tolist()),
            "total_sales": round(float(df.sales.sum()), 2),
            "average_daily_sales": round(float(daily.sales.mean()), 2),
            "start_date": str(daily.date.min().date()), "end_date": str(daily.date.max().date()),
            "daily": [{"date": str(r.date.date()), "sales": round(float(r.sales),2)} for r in daily.tail(90).itertuples()]}

@app.get("/api/products")
def products():
    df=load_data()
    return {"products": sorted(df["product"].astype(str).unique().tolist())}

@app.post("/api/demo")
def demo():
    rng=np.random.default_rng(12)
    dates=pd.date_range(end=pd.Timestamp.today().normalize()-pd.Timedelta(days=1), periods=420, freq="D")
    rows=[]
    for p,base in [("Coffee",75),("Rice",52),("Milk",90),("Biscuits",64)]:
        for i,d in enumerate(dates):
            promo=int((i%35) in (0,1,2,3))
            holiday=int(d.month in [10,11,12] and d.day in [1,15,25])
            weekly=10*np.sin(2*np.pi*d.dayofweek/7)
            annual=8*np.sin(2*np.pi*i/365)
            sales=max(0,base+weekly+annual+promo*22+holiday*30+rng.normal(0,7))
            rows.append({"date":d.date(),"product":p,"sales":round(sales,2),"promotion":promo,"holiday":holiday,"price":round(100-promo*5,2)})
    pd.DataFrame(rows).to_csv(DATA_PATH,index=False)
    return {"message":"Demo data loaded: 420 days × 4 products."}

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Please upload a .csv file.")
    try:
        content=await file.read()
        df=pd.read_csv(StringIO(content.decode("utf-8-sig")))
        df.columns=[c.strip().lower().replace(" ","_") for c in df.columns]
        # Accept common column aliases
        df=df.rename(columns={"order_date":"date","product_name":"product","quantity":"sales","units_sold":"sales",
                              "is_promotion":"promotion","promo":"promotion","is_holiday":"holiday"})
        missing=REQUIRED-set(df.columns)
        if missing: raise ValueError("Required columns: date, product, sales. Optional: promotion, holiday, price.")
        df["date"]=pd.to_datetime(df["date"],errors="coerce")
        df["sales"]=pd.to_numeric(df["sales"],errors="coerce")
        df=df.dropna(subset=["date","product","sales"])
        if df.empty: raise ValueError("No valid rows found.")
        for c in ["promotion","holiday","price"]:
            if c not in df: df[c]=0 if c!="price" else np.nan
        df.to_csv(DATA_PATH,index=False)
        return {"message":f"Uploaded {len(df)} valid rows."}
    except Exception as e: raise HTTPException(400,str(e))

class ForecastRequest(BaseModel):
    product: str
    horizon: int = 14

@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    if req.horizon < 1 or req.horizon > 90: raise HTTPException(400,"Forecast horizon must be 1–90 days.")
    df=load_data()
    df=df[df["product"].astype(str)==req.product].copy()
    if df.empty: raise HTTPException(404,"Product not found.")
    # Aggregate duplicate product/date rows, then fill missing calendar dates.
    daily=df.groupby("date").agg(sales=("sales","sum"),promotion=("promotion","max"),holiday=("holiday","max")).sort_index()
    daily=daily.asfreq("D")
    daily["sales"]=daily["sales"].interpolate().ffill().bfill()
    daily[["promotion","holiday"]]=daily[["promotion","holiday"]].fillna(0)
    y=daily.sales.astype(float)
    # Hold out the last 20% for honest historical evaluation.
    split=max(30,int(len(y)*0.8))
    split=min(split,len(y)-7) if len(y)>37 else max(1,len(y)-7)
    train,test=y.iloc[:split],y.iloc[split:]
    try:
        model=SARIMAX(train, order=(1,1,1), seasonal_order=(1,0,1,7),
                      enforce_stationarity=False,enforce_invertibility=False)
        fitted=model.fit(disp=False)
        pred=fitted.forecast(steps=len(test))
        method="SARIMA"
    except Exception:
        pred=pd.Series([train.tail(7).mean()]*len(test),index=test.index)
        method="7-day average fallback"
    rmse=float(np.sqrt(mean_squared_error(test,pred))) if len(test) else 0.0
    nonzero=test.replace(0,np.nan)
    mape=float((np.abs((test-pred)/nonzero)).replace([np.inf,-np.inf],np.nan).dropna().mean()*100) if len(test) else 0.0
    # Refit on all available history and forecast forward.
    try:
        full=SARIMAX(y,order=(1,1,1),seasonal_order=(1,0,1,7),
                     enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
        future=full.forecast(req.horizon)
        method="SARIMA"
    except Exception:
        future=pd.Series([y.tail(7).mean()]*req.horizon)
        method="7-day average fallback"
    # A conservative inventory suggestion includes 15% safety stock.
    forecast_rows=[]
    for i,val in enumerate(future):
        qty=max(0,float(val))
        forecast_rows.append({"date":str((y.index[-1]+pd.Timedelta(days=i+1)).date()),
                              "forecast":round(qty,2),"recommended_stock":int(np.ceil(qty*1.15))})
    history=[{"date":str(idx.date()),"sales":round(float(val),2)} for idx,val in y.tail(60).items()]
    return {"product":req.product,"method":method,"horizon":req.horizon,"history":history,
            "forecast":forecast_rows,"metrics":{"rmse":round(rmse,2),"mape":round(mape,2),
            "test_days":len(test)},"drivers":{"promotion_days":int(daily.promotion.sum()),
            "holiday_days":int(daily.holiday.sum())},
            "note":"Promotions and holidays are captured in the uploaded dataset and shown in the dashboard. This baseline SARIMA model forecasts from the sales time series; future promotion/holiday plans are not yet supplied as model regressors."}

app.mount("/static",StaticFiles(directory=os.path.join(os.path.dirname(__file__),"static")),name="static")
