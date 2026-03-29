import os, json
from flask import Flask, render_template, request, jsonify
from app.data_preprocessing import load_data, preprocess_data, preprocess_input
from app.model_training import train_model
from app.model_evalution import evaluate_model, load_metrics
from app.prediction import predict
from app.utils import setup_logging

app    = Flask(__name__)
logger = setup_logging()

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, 'model.pkl')
DATA_PATH   = os.path.join(BASE_DIR, 'loan_prediction.csv')

if not os.path.exists(MODEL_PATH):
    logger.info("Training model on startup (this may take ~30s for GridSearch)...")
    raw            = load_data(DATA_PATH)
    processed      = preprocess_data(raw)
    _, _, metrics  = train_model(processed)
    logger.info(f"Best model accuracy: {metrics['accuracy']:.2f}")

# ── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def make_prediction():
    try:
        raw_inputs = {
            'Gender':            request.form['Gender'],
            'Married':           request.form['Married'],
            'Dependent':         int(request.form['Dependent']),
            'Education':         request.form['Education'],
            'Self_Employed':     request.form['Self_Employed'],
            'ApplicantIncome':   float(request.form['ApplicantIncome']),
            'CoapplicantIncome': float(request.form['CoapplicantIncome']),
            'LoanAmount':        float(request.form['LoanAmount']),
            'Loan_Amount_Term':  float(request.form['Loan_Amount_Term']),
            'Credit_History':    float(request.form['Credit_History']),
            'Property_Area':     request.form['Property_Area'],
        }

        features                       = preprocess_input(raw_inputs)
        prediction, confidence, risks  = predict(features)
        result                         = "Approved" if prediction == 1 else "Rejected"

        # Human-readable labels for the summary card
        display = {
            'Gender':            raw_inputs['Gender'],
            'Married':           raw_inputs['Married'],
            'Dependents':        raw_inputs['Dependent'],
            'Education':         raw_inputs['Education'],
            'Self Employed':     raw_inputs['Self_Employed'],
            'Applicant Income':  f"₹{raw_inputs['ApplicantIncome']:,.0f}",
            'Co-applicant Inc.': f"₹{raw_inputs['CoapplicantIncome']:,.0f}",
            'Loan Amount':       f"₹{raw_inputs['LoanAmount']:,.0f}k",
            'Loan Term':         f"{int(raw_inputs['Loan_Amount_Term'])} months",
            'Credit History':    'Good' if raw_inputs['Credit_History'] == 1 else 'Poor',
            'Property Area':     raw_inputs['Property_Area'],
        }

        return render_template('result.html',
                               result=result,
                               confidence=confidence,
                               risk_factors=risks,
                               inputs=display)
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return render_template('result.html',
                               result="Error",
                               confidence=0,
                               risk_factors=[str(e)],
                               inputs={})

@app.route('/stats')
def stats():
    metrics = load_metrics()
    return render_template('stats.html', metrics=metrics)

if __name__ == '__main__':
    app.run(debug=True)
