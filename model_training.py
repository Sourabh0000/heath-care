import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
from data_preprocessing import load_and_preprocess_data

def create_model(input_shape, num_classes):
    """
    Create a neural network model for disease prediction.
    """
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_shape,)),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def train_model():
    """
    Train the disease prediction model and save it to a file.
    """
    # Load and preprocess the data
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data()
    
    # Encode the target labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Create and train the model
    model = create_model(X_train.shape[1], len(np.unique(y_train)))
    
    history = model.fit(X_train, y_train_encoded,
                        validation_data=(X_test, y_test_encoded),
                        epochs=50, batch_size=32, verbose=1)
    
    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(X_test, y_test_encoded)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Save the model
    model.save('models/disease_prediction_model.h5')
    print("Model saved successfully.")
    
    # Save label encoder classes
    np.save('models/label_encoder_classes.npy', label_encoder.classes_)
    
    return model, label_encoder, scaler

if __name__ == '__main__':
    model, label_encoder, scaler = train_model()

