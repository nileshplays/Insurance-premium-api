import pickle
import pandas as pd

# Import the model
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

MODEL_VERSION = '1.0.0'

# Get class labels from model (important for matching probabilities to class names)
class_labels = model.classes_.tolist()

def predict_output(user_input: dict):
    input_df = pd.DataFrame([user_input])

    predicted_class = model.predict(input_df)[0]

    # Get probabilities of all the classes
    probabilities = model.predict_proba(input_df)[0]
    confidence = max(probabilities) 

    # Create a mapping of: {className : probab}}
    class_probab = dict(zip(class_labels, map(lambda p: round(p, 4), probabilities)))

    # output = model.predict(input_df)[0]
    return {
        'predicted_category': predicted_class,
        'confidence': round(confidence, 4),
        'class_probabilities': class_probab
    }