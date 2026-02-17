import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

def build_dl_model(input_dim):
    """
    Builds a simple MLP Deep Learning model.
    """
    model = Sequential([
        # Hidden Layer 1
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dropout(0.2),
        
        # Hidden Layer 2
        Dense(32, activation='relu'),
        Dropout(0.2),
        
        # Output Layer (Binary Classification)
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train_dl_model(model, X_train, y_train, X_test, y_test, epochs=20, batch_size=32):
    """
    Trains the Deep Learning model and returns history.
    """
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    return history

def plot_history(history, save_path=None):
    """
    Plots training & validation accuracy and loss.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    if save_path:
        plt.savefig(save_path)
    
    # plt.show() # Commented out for non-interactive environments, but can be enabled.

if __name__ == "__main__":
    pass
