import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

print("Cargando dataset...")

df = pd.read_csv("data/clima_lluvia.csv")

X = df[["temperatura", "humedad", "presion"]].values
y = df["lluvia"].values

# División
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Escalado
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo Deep Learning
model = Sequential([
    Dense(64, activation="relu", input_shape=(3,)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
check = ModelCheckpoint("mejor_modelo_lluvia.keras", save_best_only=True)

print("Entrenando modelo...")

history = model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    callbacks=[early, check],
    verbose=1
)

print("Evaluando modelo...")

# Predicciones
pred = (model.predict(X_test_scaled) > 0.5).astype(int)

print("\n=== REPORT ===")
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))

# Gráficos
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.title("Pérdida durante el entrenamiento")
plt.xlabel("Época")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="accuracy")
plt.plot(history.history["val_accuracy"], label="val_accuracy")
plt.title("Precisión durante el entrenamiento")
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("img/entrenamiento_lluvia.png")
plt.close()

model.save("modelo_lluvia_final.keras")
print("Modelo guardado correctamente.")
