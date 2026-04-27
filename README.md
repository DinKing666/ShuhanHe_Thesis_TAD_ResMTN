# ShuhanHe_Thesis_TAD_ResMTN
Code for thesis-Research on Precipitation Prediction Based on Adaptive Differential Polynomial Networks
TAD-ResMTN: Short-Term Precipitation Prediction Model
This repository contains the full MATLAB implementation for the undergraduate thesis:
Research on Precipitation Prediction Based on Adaptive Differential Polynomial Networks
Project Overview
This project implements the Temporal Adaptive Differential Residual Multidimensional Taylor Network (TAD-ResMTN) for 0–12 hour short-term precipitation forecasting, which is designed for small and medium-sized watersheds. It also includes the original Residual Multidimensional Taylor Network (ResMTN) as the baseline model for comparison.
File Structure
TAD_ResMTN_Train.m: Main training script for the proposed TAD-ResMTN model
(Includes data loading, sample construction, model training, validation, and early stopping)
TADResMTN_Analysis.m: Post-training analysis script
(Loads trained model, evaluates test set performance, calculates metrics, and visualizes results)
ResMTN.m: Baseline ResMTN model for performance comparison
Activate.m: Activation function for ResMTN
Activate_grad.m: Gradient of activation functions
Gradient_renewal.m: Optimizer and gradient update functions
Initialization.m: Weight initialization methods
Normalization.m: Data normalization functions
Taylor_expan.m: Taylor polynomial expansion module (core of ResMTN)
Core Modules of TAD-ResMTN
Temporal Differential Unit (TDU): Extracts 1st-/2nd-order temporal difference features
Adaptive Gating Mechanism: Dynamically weights key time steps
Taylor Polynomial Network (MTN): Captures nonlinear feature interactions
Residual Fusion Module: Fuses deep and shallow features stably
Environment Requirements
MATLAB R2020b or later
Statistics and Machine Learning Toolbox
GPU acceleration (optional, for faster training)
