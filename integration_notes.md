# M2-I2 — PyTorch Housing Price Prediction

Overview

This project implements a neural network using PyTorch to predict housing prices in Jordan (JOD) based on structured property data. The model is trained on tabular data and produces continuous numerical predictions.

1. Model Objective
Target Variable

price_jod: The price of the property in Jordanian Dinar (JOD).

Input Features

The model uses the following five input features:

area_sqm – Property area in square meters

bedrooms – Number of bedrooms

floor – Floor level of the property

age_years – Property age in years

distance_to_center_km – Distance from the city center in kilometers

2. Model Architecture

The neural network is defined as:

Input Layer: 5 features

Hidden Layer: 32 neurons with ReLU activation

Output Layer: 1 neuron

Structure:
Linear(5 → 32) → ReLU → Linear(32 → 1)

3. Training Configuration

The model was trained with the following configuration:

Number of Epochs: 100

Learning Rate: 0.01

Optimizer: Adam

Loss Function: Mean Squared Error (MSELoss)

4. Data Preprocessing

All input features were standardized before training using:

X_scaled = (X - mean) / standard deviation

This step ensures that all features are on a similar scale, which improves convergence during training.

5. Training Outcome

The training process showed a consistent decrease in loss over time:

Epoch 0: Loss = 1,950,604,544

Epoch 10: Loss = 1,950,494,208

Epoch 20: Loss = 1,950,341,632

Epoch 30: Loss = 1,950,103,808

Epoch 40: Loss = 1,949,744,512

Epoch 50: Loss = 1,949,227,776

Epoch 60: Loss = 1,948,521,600

Epoch 70: Loss = 1,947,601,920

Epoch 80: Loss = 1,946,452,992

Epoch 90: Loss = 1,945,066,880

Final Observation

The loss decreased from 1,950,604,544 to approximately 1,945,066,880, indicating that the model is learning, although the improvement is gradual.

6. Behavioral Observation

A key observation during training is that the loss decreases very slowly and almost linearly across epochs.

This suggests that:

The model is learning, but at a slow rate

The learning rate or model complexity may not be optimal

The model may require more epochs or better feature scaling to achieve stronger improvements

7. Output

After training, predictions are generated and saved to:

predictions.csv

The output file contains:

actual: Ground truth prices

predicted: Model predictions

8. Conclusion

The model successfully trains and reduces loss over time, confirming that it is able to learn from the input features. However, the relatively slow decrease in loss indicates that further optimization may be required to improve performance.

9. Suggested Improvements

Increase the number of training epochs

Tune the learning rate

Experiment with deeper architectures

Evaluate performance using MAE or RMSE

Split data into training and testing sets for better validation