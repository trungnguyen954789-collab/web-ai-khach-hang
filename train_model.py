import numpy as np
import  pandas as  pd
from sklearn.ensemble  import  RandomForestClassifier
from  sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib

data = {
    "so_lan_mua":          [10, 8, 12, 1, 2, 1, 15, 2, 7, 0],
    "Tong_chi_tieu":       [5000, 4200, 6000, 300, 500, 200, 8000, 400, 3500, 100],
    "So_ngay_chua_quay_lai": [3, 5, 2, 45, 30, 60, 1, 40, 7, 90],
    "roi_bo":              [0, 0, 0, 1, 1, 1, 0, 1, 0, 1]
}

df=pd.DataFrame(data)

X=df[["so_lan_mua","Tong_chi_tieu","So_ngay_chua_quay_lai"]]
y=df["roi_bo"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42)

model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,y_train)
du_doan=model.predict(X_test)
do_chinh_xac=accuracy_score(y_test,du_doan)

if du_doan[0]==1:
    print("Khách hàng có nguy cơ rời  bỏ")
else:
    print("khách  hàng sẽ không rời bỏ")


joblib.dump(model,"traindulieu.pkl")