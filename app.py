from flask import Flask,render_template,request
import joblib

app=Flask(__name__)
model=joblib.load("traindulieu.pkl")

@app.route("/",methods=["GET","POST"])
def home():
    ket_qua="chưa có dữ liệu"
    
    if request.method=="POST":
    
        so_lan_mua=float(request.form["so_lan_mua"])
        tong_chi_tieu=float(request.form["Tong_chi_tieu"])
        So_ngay_chua_quay_lai=float(request.form["So_ngay_chua_quay_lai"])
        
        du_doan=model.predict([[so_lan_mua,tong_chi_tieu,So_ngay_chua_quay_lai]])
        
        if du_doan[0]==1:
            ket_qua="Cảnh báo:Khách hàng có nguy cơ ròi bỏ!"
        else:
            ket_qua="Tốt:Khách hàng trung thành "
    
    return render_template("index.html",ket_qua=ket_qua)
if __name__=="__main__":
    app.run(debug=True)