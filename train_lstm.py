import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def get_3d_angle(a, b, c):
    ba, bc = a - b, c - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0: return 0
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / norm, -1.0, 1.0)))

X, y = [], []
SEQ_LEN = 60 

print("Scanning Simplified folder...")
# List all files and filter for only .txt files
files = [f for f in os.listdir("Simplified") if f.endswith(".txt")]

for filename in files:
    parts = filename.split('_')
    
    # FIX: Ensure the file follows the naming convention (needs at least 5 underscores)
    if len(parts) < 6:
        print(f"Skipping non-dataset file: {filename}")
        continue
        
    if parts[2] == "0": # Gesture 0 (Elbow Flexion Left)
        try:
            data = np.loadtxt(os.path.join("Simplified", filename), delimiter=',')
            # Dataset mapping: Columns 12-14 (ShoulderL), 15-17 (ElbowL), 18-20 (WristL)
            # In our 75-column simplified file, these are indices 4, 5, and 6 
            frames = data.reshape(-1, 25, 3)
            angles = [get_3d_angle(f[4], f[5], f[6]) for f in frames]
            
            if len(angles) >= SEQ_LEN:
                X.append(angles[:SEQ_LEN])
                # Mapping: Dataset '1' (Correct) -> 0, '2' (Incorrect) -> 1 
                y.append(0 if parts[4] == "1" else 1)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if len(X) == 0:
    print("Error: No valid training data found. Check your folder structure!")
else:
    X = np.array(X).reshape(-1, SEQ_LEN, 1)
    y = np.array(y)

    model = tf.keras.Sequential([
        layers.Input(shape=(SEQ_LEN, 1)),
        layers.LSTM(64),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=20, verbose=1)
    model.save("elbow_model.h5")
    print("\nSuccess! 'elbow_model.h5' is ready.")