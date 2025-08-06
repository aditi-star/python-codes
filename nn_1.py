from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Flatten, Dense, Input
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Load CSV (each column is a dataset)
df = pd.read_csv("temp_10sets_model_1.csv", na_values=[""])


data = df.values.T
X = data[:10, :]  
y = data[10:20, :]/1000  
X = X[:, :, np.newaxis]  
y = y                  
# =============================================================================
# model = Sequential([
#     Input(shape=(30, 1)),               # 30 time steps, 1 feature
#     Conv1D(32, kernel_size=5, activation='relu'),
#     Flatten(),
#     Dense(64, activation='relu'),
#     Dense(30)                           # Predict 30 mortality values
# ])
# =============================================================================
model = Sequential([
    Input(shape=(30, 1)),
    Conv1D(16, kernel_size=3, activation='relu'),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(128, activation='sigmoid'),
    Dense(128, activation='sigmoid'),
    Dense(30)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=400, verbose=1)

#########################
new_temp=data[20,:]
new_temp_2=np.array([new_temp])
new_temp_1 = new_temp_2[:, :, np.newaxis]
y_synthetic=[]
y_synthetic=data[21,:]/1000
y_synthetic=np.array(y_synthetic)
predicted_mortality = model.predict(new_temp_1)
t_value=np.linspace(1, 30, num=30)
plt.figure(figsize=(10, 6))
plt.plot(t_value,y_synthetic)
plt.plot(t_value,predicted_mortality.T,color='r')
plt.show()