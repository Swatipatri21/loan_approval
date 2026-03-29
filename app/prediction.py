import joblib
import numpy as np

def predict(input_df):
    """Return (prediction, confidence_score, risk_factors)."""
    model = joblib.load('model.pkl')

    prediction    = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    confidence    = round(float(max(probabilities)) * 100, 1)

    # Risk factor analysis — compare each input to feature importances
    importances = dict(zip(input_df.columns, model.feature_importances_))
    sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)

    # Label thresholds for human-readable risk hints
    RISK_LABELS = {
        'Credit_History':    lambda v: v < 0.5,
        'LoanAmount':        lambda v: v > 1.0,   # scaled: >1 std above mean = high
        'ApplicantIncome':   lambda v: v < -0.5,  # scaled: below mean = low income
        'Loan_Amount_Term':  lambda v: v < -0.5,
        'CoapplicantIncome': lambda v: v < -0.5,
    }
    RISK_MESSAGES = {
        'Credit_History':    'Poor credit history',
        'LoanAmount':        'High loan amount relative to income',
        'ApplicantIncome':   'Low applicant income',
        'Loan_Amount_Term':  'Short loan term increases EMI burden',
        'CoapplicantIncome': 'No co-applicant income support',
        'Dependent':         'High number of dependents',
        'Self_Employed':     'Self-employment adds income uncertainty',
    }

    risk_factors = []
    if prediction == 0:  # Only show risk factors on rejection
        for feat, check in RISK_LABELS.items():
            val = float(input_df[feat].iloc[0])
            if check(val) and feat in RISK_MESSAGES:
                risk_factors.append(RISK_MESSAGES[feat])

        # Always show top-2 important features as context
        for feat, _ in sorted_features[:2]:
            msg = RISK_MESSAGES.get(feat)
            if msg and msg not in risk_factors:
                val = float(input_df[feat].iloc[0])
                threshold_fn = RISK_LABELS.get(feat)
                if threshold_fn and threshold_fn(val):
                    risk_factors.append(msg)

    return prediction, confidence, risk_factors[:3]  # max 3 reasons
