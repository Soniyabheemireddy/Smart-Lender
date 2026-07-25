import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Core Model and Preprocessor paths
MODEL_PATH = 'model.pkl'
PREPROCESSOR_PATH = 'preprocessor.pkl'

# Global references for loaded pipeline
model = None
preprocessor = None

def load_ml_resources():
    """
    Attempts to load the serialized XGBoost model and Preprocessor pipeline.
    """
    global model, preprocessor
    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            preprocessor = joblib.load(PREPROCESSOR_PATH)
            print("Successfully loaded model.pkl and preprocessor.pkl.")
            return True
        except Exception as e:
            print(f"Error loading model/preprocessor binary: {str(e)}")
            return False
    else:
        print("Model binary files not found. Please run train_model.py first.")
        return False

@app.route('/')
def home():
    # Verify resources are loaded
    model_loaded = (model is not None and preprocessor is not None)
    if not model_loaded:
        load_ml_resources()
    return render_template('index.html', model_loaded=(model is not None))

@app.route('/predict', methods=['POST'])
def predict():
    global model, preprocessor
    
    # Reload model if somehow not initialized
    if model is None or preprocessor is None:
        success = load_ml_resources()
        if not success:
            return jsonify({
                "status": "error",
                "message": "Machine learning model binaries are missing. Please run train_model.py first."
            }), 500

    try:
        # Extract inputs from request (handles both JSON and form urlencoded)
        if request.is_json:
            data = request.json
        else:
            data = request.form.to_dict()

        # Define expected schema
        schema = [
            'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
            'Credit_History', 'Property_Area'
        ]
        
        # Parse inputs with appropriate default types
        parsed_data = {}
        for feature in schema:
            val = data.get(feature, '')
            if val is None or val == '':
                # Handle nulls
                parsed_data[feature] = None
            elif feature in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
                try:
                    parsed_data[feature] = float(val)
                except ValueError:
                    parsed_data[feature] = None
            else:
                parsed_data[feature] = str(val)
                
        # Construct Pandas DataFrame for input
        input_df = pd.DataFrame([parsed_data])
        
        # Match columns precisely
        input_df = input_df[schema]
        
        # Preprocess features
        processed_input = preprocessor.transform(input_df)
        
        # Run inference
        pred_class = model.predict(processed_input)[0]  # 0 or 1
        pred_prob = model.predict_proba(processed_input)[0]  # Array of probabilities [P(0), P(1)]
        
        # Map predictions
        if pred_class == 1:
            prediction_str = "Approved"
            confidence_score = float(pred_prob[1]) * 100
        else:
            prediction_str = "Rejected"
            confidence_score = float(pred_prob[0]) * 100
            
        # Calculate Risk and Explainability Flags
        # 1. Debt-to-Income / Loan-to-Income (LTI) ratio (annual total household income vs total loan size)
        app_inc = float(parsed_data.get('ApplicantIncome') or 0)
        coapp_inc = float(parsed_data.get('CoapplicantIncome') or 0)
        loan_amt = float(parsed_data.get('LoanAmount') or 0)
        credit_history = parsed_data.get('Credit_History')
        
        total_income = app_inc + coapp_inc
        annual_income = total_income * 12
        loan_total = loan_amt * 1000
        
        lti_ratio = (loan_total / annual_income) if annual_income > 0 else 999.0
        
        # Risk assessment mapping
        if prediction_str == "Approved":
            # Approved with bad credit history is highly unlikely but would be medium risk
            if credit_history == 0.0:
                risk_level = "Medium Risk"
            elif lti_ratio > 4.0:
                risk_level = "Medium Risk"
            elif confidence_score < 75.0:
                risk_level = "Medium Risk"
            else:
                risk_level = "Low Risk"
        else:
            if credit_history == 0.0 or lti_ratio > 4.5:
                risk_level = "High Risk"
            else:
                risk_level = "Medium Risk"

        # Construct analytical details for explanation panel
        details = {
            "monthly_household_income": f"₹{total_income:,.2f}",
            "loan_amount_requested": f"₹{loan_total:,.2f}",
            "loan_to_annual_income_ratio": f"{lti_ratio:.2%}" if lti_ratio < 999.0 else "N/A",
            "has_credit_history": "Yes (Good Score)" if credit_history == 1.0 else ("No (Bad/None)" if credit_history == 0.0 else "Unknown"),
            "lti_warning": lti_ratio > 4.0,
            "credit_warning": credit_history == 0.0
        }

        return jsonify({
            "status": "success",
            "prediction": prediction_str,
            "confidence_score": round(confidence_score, 1),
            "risk_level": risk_level,
            "details": details
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Prediction failed due to server error: {str(e)}"
        }), 500

if __name__ == '__main__':
    # Initial load on start
    load_ml_resources()
    app.run(debug=True, port=5000)
