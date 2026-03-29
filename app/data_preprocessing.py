import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

CORRECT_COLUMNS = ['Loan_ID', 'Gender', 'Married', 'Dependent', 'Education',
                   'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
                   'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
                   'Property_Area', 'Loan_Status']

CATEGORICAL_COLS = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
SCALE_COLS       = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
FEATURE_ORDER    = ['Gender', 'Married', 'Dependent', 'Education', 'Self_Employed',
                    'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                    'Loan_Amount_Term', 'Credit_History', 'Property_Area']

def load_data(filepath):
    data = pd.read_csv(filepath, skiprows=1, header=None, names=CORRECT_COLUMNS)
    return data

def preprocess_data(data):
    df = data.copy()
    df.drop(columns=['Loan_ID'], inplace=True, errors='ignore')
    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})
    df['Dependent'] = df['Dependent'].replace('3+', 3).fillna(0).astype(int)

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    for col in SCALE_COLS + ['Credit_History']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    le_dict = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
    joblib.dump(le_dict, 'encoders.pkl')

    scaler = StandardScaler()
    df[SCALE_COLS] = scaler.fit_transform(df[SCALE_COLS])
    joblib.dump(scaler, 'scaler.pkl')

    return df

def preprocess_input(input_dict):
    le_dict = joblib.load('encoders.pkl')
    scaler  = joblib.load('scaler.pkl')
    d = dict(input_dict)

    for col in CATEGORICAL_COLS:
        if col in d and col in le_dict:
            try:
                d[col] = int(le_dict[col].transform([str(d[col])])[0])
            except ValueError:
                d[col] = 0

    scale_df = pd.DataFrame([[d[c] for c in SCALE_COLS]], columns=SCALE_COLS)
    scaled = scaler.transform(scale_df)[0]
    for i, col in enumerate(SCALE_COLS):
        d[col] = scaled[i]

    return pd.DataFrame([[d[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)
