from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    import numpy as np

    try:
        # Get form data
        form = request.form

        # 🔴 Validation check
        required_fields = ["tenure", "MonthlyCharges", "TotalCharges"]
        for field in required_fields:
            if not form.get(field):
                return render_template("index.html", 
                                       error="⚠️ Please fill all required fields")

        input_data = np.zeros(len(columns))

        # Numeric
        tenure = float(form["tenure"])
        monthly = float(form["MonthlyCharges"])
        total = float(form["TotalCharges"])

        if "tenure" in columns:
            input_data[columns.index("tenure")] = tenure

        if "MonthlyCharges" in columns:
            input_data[columns.index("MonthlyCharges")] = monthly

        if "TotalCharges" in columns:
            input_data[columns.index("TotalCharges")] = total

        # Helper
        def set_one_hot(feature, value):
            col = f"{feature}_{value}"
            if col in columns:
                input_data[columns.index(col)] = 1

        # Categorical
        set_one_hot("Contract", form.get("Contract"))
        set_one_hot("InternetService", form.get("InternetService"))
        set_one_hot("PaymentMethod", form.get("PaymentMethod"))

        set_one_hot("gender", form.get("gender"))
        set_one_hot("Partner", form.get("Partner"))
        set_one_hot("Dependents", form.get("Dependents"))
        set_one_hot("PhoneService", form.get("PhoneService"))
        set_one_hot("StreamingTV", form.get("StreamingTV"))
        set_one_hot("PaperlessBilling", form.get("PaperlessBilling"))

        if "SeniorCitizen" in columns:
            input_data[columns.index("SeniorCitizen")] = int(form.get("SeniorCitizen", 0))

        # reshape
        input_data = input_data.reshape(1, -1)

        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        result = "Churn" if prediction == 1 else "No Churn"
        confidence = round(float(prob) * 100, 2)

        return render_template("index.html",
                               prediction=result,
                               confidence=confidence)

    except Exception as e:
        return render_template("index.html",
                               error=f"⚠️ Error: {str(e)}")

if __name__ == "__main__":
    app.run(host='0.0.0.0',port=10000)