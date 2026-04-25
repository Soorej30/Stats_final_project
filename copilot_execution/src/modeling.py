# modeling.py

import pandas as pd
import statsmodels.api as sm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def linear_regression_model(X, y):
    """
    Fits a linear regression model to the data.
    
    Parameters:
    X (DataFrame): The independent variables.
    y (Series): The dependent variable.
    
    Returns:
    results: The fitted model results.
    """
    X = sm.add_constant(X)  # Adds a constant term to the predictor
    model = sm.OLS(y, X)  # Ordinary Least Squares regression
    results = model.fit()
    return results

def check_assumptions(results):
    """
    Checks the assumptions of the linear regression model.
    
    Parameters:
    results: The fitted model results.
    
    Returns:
    assumptions: A dictionary containing the results of assumption checks.
    """
    assumptions = {}
    
    # Check for normality of residuals
    residuals = results.resid
    assumptions['normality'] = sm.stats.shapiro(residuals)[1] > 0.05  # p-value > 0.05 indicates normality
    
    # Check for homoscedasticity
    assumptions['homoscedasticity'] = sm.stats.diagnostic.het_breuschpagan(residuals, results.model.exog)[1] > 0.05  # p-value > 0.05 indicates homoscedasticity
    
    # Check for independence
    assumptions['independence'] = np.abs(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]) < 0.1  # Correlation close to 0 indicates independence
    
    return assumptions

def plot_residuals(results):
    """
    Plots the residuals of the regression model.
    
    Parameters:
    results: The fitted model results.
    """
    residuals = results.resid
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.title('Residuals Distribution')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.axvline(0, color='red', linestyle='--')
    plt.show()

def interpret_results(results):
    """
    Provides a plain-English interpretation of the regression results.
    
    Parameters:
    results: The fitted model results.
    
    Returns:
    interpretation: A string summarizing the results.
    """
    interpretation = f"Model Summary:\n{results.summary()}\n"
    interpretation += f"R-squared: {results.rsquared:.4f}\n"
    interpretation += f"Coefficients:\n{results.params}\n"
    interpretation += f"P-values:\n{results.pvalues}\n"
    return interpretation