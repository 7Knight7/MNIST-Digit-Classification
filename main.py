import argparse
import numpy as np
import gzip
import os
import struct
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
def load_mnist_from_files(path):
    def load_images(filename):
        with gzip.open(os.path.join(path, filename), 'rb') as f:
            _, num, rows, cols = struct.unpack(">IIII", f.read(16))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            data = data.reshape(num, rows * cols)
            return data
    def load_labels(filename):
        with gzip.open(os.path.join(path, filename), 'rb') as f:
            _, num = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)
            return labels
    X_train = load_images("train-images-idx3-ubyte.gz")
    y_train = load_labels("train-labels-idx1-ubyte.gz")
    X_test = load_images("t10k-images-idx3-ubyte.gz")
    y_test = load_labels("t10k-labels-idx1-ubyte.gz")
    return (X_train, y_train), (X_test, y_test)
def run_knn(X_train, y_train, X_test, y_test):
    print("Training KNN model...")
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"KNN Accuracy: {acc * 100:.2f}%")
def run_svm(X_train, y_train, X_test, y_test):
    print("Training SVM model...")
    svm = SVC(kernel='rbf', gamma=0.05)
    svm.fit(X_train, y_train)
    preds = svm.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"SVM Accuracy: {acc * 100:.2f}%")
def run_rfc(X_train, y_train, X_test, y_test):
    print("Training Random Forest Classifier model...")
    rfc = RandomForestClassifier(n_estimators=100)
    rfc.fit(X_train, y_train)
    preds = rfc.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Random Forest Accuracy: {acc * 100:.2f}%")
def build_cnn_model(input_shape, num_classes):
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model
def run_cnn(save_model_flag, load_model_flag, weights_file):
    print("Loading MNIST data using Keras...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.reshape(X_train.shape[0], 28, 28, 1).astype('float32') / 255
    X_test = X_test.reshape(X_test.shape[0], 28, 28, 1).astype('float32') / 255
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    if load_model_flag and os.path.exists(weights_file):
        print(f"Loading saved CNN weights from {weights_file}")
        model = build_cnn_model((28, 28, 1), 10)
        model.load_weights(weights_file)
    else:
        print("Training new CNN model...")
        model = build_cnn_model((28, 28, 1), 10)
        model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5, batch_size=128, verbose=2)
        if save_model_flag:
            print(f"Saving CNN weights to {weights_file}")
            model.save_weights(weights_file)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"CNN Accuracy: {acc * 100:.2f}%")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Handwritten Digit Recognition (ML & DL)")
    parser.add_argument("--model", type=str, choices=["knn", "svm", "rfc", "cnn"], required=True, help="Model to train/test")
    parser.add_argument("--data_path", type=str, default="./dataset", help="Path to MNIST dataset (for ML models)")
    parser.add_argument("--save_model", type=int, default=0, help="Save CNN model weights")
    parser.add_argument("--load_model", type=int, default=0, help="Load existing CNN model weights")
    parser.add_argument("--save_weights", type=str, default="cnn_weights.hdf5", help="CNN weights file name")
    args = parser.parse_args()
    if args.model in ["knn", "svm", "rfc"]:
        print(f"Loading MNIST dataset from {args.data_path} ...")
        (X_train, y_train), (X_test, y_test) = load_mnist_from_files(args.data_path)
        X_train, X_test = X_train / 255.0, X_test / 255.0
        if args.model == "knn":
            run_knn(X_train, y_train, X_test, y_test)
        elif args.model == "svm":
            run_svm(X_train, y_train, X_test, y_test)
        elif args.model == "rfc":
            run_rfc(X_train, y_train, X_test, y_test)
    elif args.model == "cnn":
        run_cnn(args.save_model, args.load_model, args.save_weights)
