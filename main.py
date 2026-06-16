import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

df = sns.load_dataset('titanic')

cols_to_drop = ['class', 'who', 'adult_male', 'deck', 
                'embark_town', 'alive', 'alone']

df = df.drop(columns=cols_to_drop)

# print(df.columns.tolist())

df['age'] = df['age'].fillna(df['age'].median())

df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])


df['sex'] = df['sex'].map({'male' : 0, 'female' : 1})
df['embarked'] = df['embarked'].map({'S' : 0,'C': 1,'Q' : 2})


X = df.drop(columns=['survived']) 
y = df['survived']                


X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      
    random_state=42     
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = keras.Sequential([
    keras.Input(shape=(7,)),
    keras.layers.Dense(16,activation='relu'),
    keras.layers.Dense(8,activation='relu'),
    keras.layers.Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    epochs = 50,
    batch_size = 32,
    validation_split = 0.2,
    verbose = 0
)

import numpy as np


passenger_1 = np.array([[1, 1, 28, 0, 0, 100, 0]])

passenger_2 = np.array([[3, 0, 22, 1, 0, 7.25, 0]])

passenger_1_scaled = scaler.transform(passenger_1)
passenger_2_scaled = scaler.transform(passenger_2)

pred_1 = model.predict(passenger_1_scaled, verbose=0)[0][0]
pred_2 = model.predict(passenger_2_scaled, verbose=0)[0][0]

print(f"Wealthy woman (1st class, age 28):")
print(f"  Survival probability: {pred_1*100:.1f}%")
print(f"  Prediction: {'SURVIVED' if pred_1 > 0.5 else 'DIED'}")

print(f"\nPoor man (3rd class, age 22):")
print(f"  Survival probability: {pred_2*100:.1f}%")
print(f"  Prediction: {'SURVIVED' if pred_2 > 0.5 else 'DIED'}")




