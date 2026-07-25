import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Classifiers
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# Configure plot style
sns.set_theme(style="darkgrid")
plt.rcParams.update({'figure.figsize': (10, 6), 'axes.labelsize': 12, 'axes.titlesize': 14})

# Define features schema
NUMERIC_FEATURES = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
CATEGORICAL_FEATURES = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Credit_History', 'Property_Area']
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def generate_synthetic_data(n_samples=1200, random_state=42):
    """
    Generates a realistic synthetic dataset simulating loan application features
    correlated with approval outcomes to train and evaluate ML classifiers.
    """
    np.random.seed(random_state)
    
    # Feature distributions matching typical demographics/financial ratios
    gender = np.random.choice(['Male', 'Female'], size=n_samples, p=[0.78, 0.22])
    married = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.65, 0.35])
    dependents = np.random.choice(['0', '1', '2', '3+'], size=n_samples, p=[0.57, 0.15, 0.15, 0.13])
    education = np.random.choice(['Graduate', 'Not Graduate'], size=n_samples, p=[0.78, 0.22])
    self_employed = np.random.choice(['Yes', 'No'], size=n_samples, p=[0.14, 0.86])
    
    # Applicant Income (Log-normal distribution to resemble realistic skewed wealth profiles)
    applicant_income = np.random.lognormal(mean=8.4, sigma=0.55, size=n_samples).astype(int)
    applicant_income = np.clip(applicant_income, 1500, 30000)
    
    # Coapplicant Income (Lognormal with 40% zero-income cases)
    coapplicant_income = np.random.lognormal(mean=7.2, sigma=0.8, size=n_samples).astype(int)
    has_no_coapplicant = np.random.rand(n_samples) < 0.4
    coapplicant_income[has_no_coapplicant] = 0
    coapplicant_income = np.clip(coapplicant_income, 0, 15000)
    
    # Loan Amount in thousands (correlated with total household income)
    total_income = applicant_income + coapplicant_income
    # Loan amount is roughly 2x to 4x total monthly income, scaled to thousands
    loan_amount = (total_income * np.random.uniform(1.8, 3.8, size=n_samples) / 100).astype(int)
    loan_amount = np.clip(loan_amount, 15, 650)
    
    # Loan Term in months (Mostly 360 months/30 years)
    loan_term = np.random.choice([120, 180, 240, 300, 360, 480], size=n_samples, p=[0.02, 0.05, 0.03, 0.02, 0.83, 0.05])
    
    # Credit History (Highly critical binary check: 1.0 = good history, 0.0 = poor/none)
    credit_history = np.random.choice([1.0, 0.0], size=n_samples, p=[0.82, 0.18])
    
    # Property Location
    property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], size=n_samples, p=[0.33, 0.38, 0.29])
    
    df = pd.DataFrame({
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'Property_Area': property_area
    })
    
    # Score-based rules mapping to define Loan Approval status (Y/N)
    # This forms a logical pattern that ML models can learn, with added noise.
    scores = np.zeros(n_samples)
    for i in range(n_samples):
        score = 0.0
        
        # Credit history is the dominant factor (provides 0.6 points)
        if credit_history[i] == 1.0:
            score += 0.60
        else:
            score += 0.05  # Without credit history, approval is very difficult
            
        # Debt-to-income indicators
        tot_inc = total_income[i]
        loan_amt_val = loan_amount[i]
        
        # Annualized household income divided by total loan amount
        annual_inc = tot_inc * 12
        loan_total_val = loan_amt_val * 1000
        income_to_loan_ratio = annual_inc / loan_total_val if loan_total_val > 0 else 5.0
        
        if income_to_loan_ratio > 3.0:
            score += 0.15
        elif income_to_loan_ratio > 1.8:
            score += 0.10
        else:
            score -= 0.15  # Heavy penalty for high debt leverage
            
        # Graduate status preference
        if education[i] == 'Graduate':
            score += 0.05
            
        # Regional variances (Semiurban regions have higher approval historical indexes)
        if property_area[i] == 'Semiurban':
            score += 0.08
        elif property_area[i] == 'Rural':
            score -= 0.05
            
        # Married status (indicates double income or stability in applications)
        if married[i] == 'Yes':
            score += 0.05
            
        # Dependents drag
        if dependents[i] in ['3+', '2']:
            score -= 0.05
            
        # Self-employed risk adjustment
        if self_employed[i] == 'Yes':
            score -= 0.05
            
        scores[i] = score
        
    # Inject gaussian noise to make predictions non-deterministic (accuracies ~80-85% test)
    noise = np.random.normal(0, 0.06, n_samples)
    final_scores = scores + noise
    
    # Threshold classification
    loan_status = np.where(final_scores >= 0.48, 'Y', 'N')
    df['Loan_Status'] = loan_status
    
    # Introduce small missing value occurrences (1.5% frequency) to test simple imputation logic
    for col in df.columns:
        if col != 'Loan_Status':
            mask = np.random.rand(n_samples) < 0.015
            df.loc[mask, col] = np.nan
            
    return df

def build_preprocessing_pipeline():
    """
    Creates and returns the ColumnTransformer pipeline containing imputation,
    scaling for numeric features, and one-hot encoding for categorical features.
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    
    return preprocessor

def main():
    print("--- Starting Smart Lender ML Pipeline ---")
    
    # 1. Synthesize Data
    print("Generating synthetic dataset...")
    df = generate_synthetic_data(n_samples=1500, random_state=42)
    
    # Export synthetic data for reference/auditing
    df.to_csv("loan_data_synthetic.csv", index=False)
    print(f"Dataset generated and saved. Shape: {df.shape}")
    print(f"Class distribution:\n{df['Loan_Status'].value_counts(normalize=True)}")
    
    # Split into features (X) and target (y)
    X = df[ALL_FEATURES]
    # Map Loan Status Y -> 1, N -> 0
    y = df['Loan_Status'].map({'Y': 1, 'N': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # 2. Fit Preprocessing Pipeline on training data
    print("Fitting preprocessing transformer...")
    preprocessor = build_preprocessing_pipeline()
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print(f"Preprocessed train shape: {X_train_processed.shape}")
    
    # 3. Model Training & Evaluation Comparison
    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
        'XGBoost Classifier': XGBClassifier(
            n_estimators=80, 
            max_depth=4, 
            learning_rate=0.08,
            use_label_encoder=False, 
            eval_metric='logloss',
            random_state=42
        )
    }
    
    results = {}
    
    print("\nEvaluating classifiers:")
    for name, clf in models.items():
        # Fit model
        clf.fit(X_train_processed, y_train)
        
        # Predict
        train_preds = clf.predict(X_train_processed)
        test_preds = clf.predict(X_test_processed)
        
        # Score
        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        
        results[name] = {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'model': clf
        }
        
        print(f" - {name}: Train Acc = {train_acc:.4f} | Test Acc = {test_acc:.4f}")
        
    # 4. Generate & Save Comparison Plot
    os.makedirs("static/images", exist_ok=True)
    
    model_names = list(results.keys())
    train_accs = [results[name]['train_accuracy'] * 100 for name in model_names]
    test_accs = [results[name]['test_accuracy'] * 100 for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    # Elegant custom colors
    rects1 = ax.bar(x - width/2, train_accs, width, label='Train Accuracy', color='#6366f1') # Indigo
    rects2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', color='#10b981')  # Emerald
    
    ax.set_ylabel('Accuracy (%)', color='#f3f4f6')
    ax.set_title('Classifier Performance Comparison', color='#f3f4f6', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, color='#f3f4f6')
    ax.legend(facecolor='#1f2937', edgecolor='#374151', labelcolor='#f3f4f6')
    
    # Customizing look for dark theme match
    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#1f2937')
    ax.tick_params(colors='#f3f4f6')
    ax.yaxis.label.set_color('#f3f4f6')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#9ca3af')
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', color='#f3f4f6', fontsize=9)
            
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plot_path = "static/images/accuracy_comparison.png"
    plt.savefig(plot_path, facecolor=fig.get_facecolor(), edgecolor='none', dpi=150)
    plt.close()
    print(f"\nSaved accuracy comparison chart to: {plot_path}")
    
    # 5. Export Selected XGBoost Model & Preprocessing Pipeline
    best_model_name = 'XGBoost Classifier'
    best_model = results[best_model_name]['model']
    
    # Detailed report for XGBoost
    test_preds = best_model.predict(X_test_processed)
    print(f"\nClassification Report for {best_model_name} (Test Set):")
    print(classification_report(y_test, test_preds, target_names=['Rejected', 'Approved']))
    
    print("Serializing best model and preprocessor...")
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(preprocessor, 'preprocessor.pkl')
    
    print("\nSuccess! Files exported:")
    print(" - Model Binary: model.pkl")
    print(" - Preprocessor Transformer: preprocessor.pkl")
    print("--- ML Pipeline Complete ---")

if __name__ == '__main__':
    main()
