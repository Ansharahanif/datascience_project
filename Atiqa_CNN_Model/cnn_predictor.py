
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = "CNN_Final_Artifacts"

model = load_model(f"{BASE_DIR}/IDS_CNN_Model.keras")

with open(f"{BASE_DIR}/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open(f"{BASE_DIR}/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

def predict_sentiment(review):

    sequence = tokenizer.texts_to_sequences([review])

    padded = pad_sequences(
        sequence,
        maxlen=200,
        padding="post",
        truncating="post"
    )

    probability = float(model.predict(padded, verbose=0)[0][0])

    sentiment = label_encoder.inverse_transform(
        [int(probability >= 0.5)]
    )[0]

    return {
        "sentiment": str(sentiment),
        "probability": probability
    }
