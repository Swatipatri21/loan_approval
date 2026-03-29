import logging

def validate_input(input_data, expected_length=10):
    """Validate input data for prediction."""
    if len(input_data) != expected_length:
        raise ValueError(f"Expected {expected_length} inputs, got {len(input_data)}")
    return True

def setup_logging():
    """Set up logging for the application."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def get_feature_names():
    """Return feature names used for prediction input."""
    return ['Gender', 'Married', 'Dependent', 'Education', 'Self_Employed',
            'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
            'Credit_History', 'Property_Area']
