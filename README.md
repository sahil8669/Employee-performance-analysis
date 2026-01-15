# Employee Performance Analysis  

This project analyzes **employee performance** using machine learning models. It identifies key factors influencing performance and predicts performance ratings based on employee data.  

## 🔹 Features
- Data preprocessing (encoding, scaling, PCA for dimensionality reduction)  
- Class balancing using **SMOTE** (or oversampling fallback)  
- Model training with **SVM, Random Forest, and ANN (MLPClassifier)**  
- Model evaluation with accuracy & classification report  
- Best model is selected and saved as a reusable pipeline  
- Inference function to predict performance for new employee records  

---

## 📂 Project Structure
```
├── employee_performance.csv   # Dataset (or synthetic data generated if missing)
├── artifacts/
│   └── employee_performance_pipeline.pkl   # Saved model + preprocessing pipeline
├── employee_performance.ipynb  # Notebook with step-wise code
└── README.md
```

---

## ⚙️ Installation
Make sure you have **Python 3.8+** installed, then install dependencies:

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

If `imbalanced-learn` is not available, the code falls back to a simple oversampling method.

---

## 🚀 Usage

### 1. Run the notebook
Open `employee_performance.ipynb` in Jupyter/Colab and execute step by step.

### 2. Train models
The notebook:
- Preprocesses data  
- Balances classes  
- Trains SVM, RandomForest, ANN  
- Selects the best model automatically  

### 3. Save & load model
The best model + preprocessing steps are saved in:
```
artifacts/employee_performance_pipeline.pkl
```

### 4. Predict new employee’s performance
Example:
```python
from predict import predict_single

example = {
    "Age": 31,
    "YearsAtCompany": 3,
    "MonthlyIncome": 42000,
    "TrainingTimesLastYear": 2,
    "Department": "Engineering",
    "JobRole": "Junior",
    "Gender": "Male",
    "Overtime": "No"
}
print(predict_single(example))
```

---

## 📊 Models Used
- **SVM (Support Vector Machine)**  
- **Random Forest**  
- **ANN (Artificial Neural Network / MLPClassifier)**  

The system evaluates all and selects the **best-performing model**.  

---

## 📌 Notes
- If `employee_performance.csv` is not found, a synthetic dataset is auto-generated.  
- PCA reduces dimensionality while retaining **95% variance**.  
- Modify the dataset and retrain to adapt for real-world use.  

---

## ✨ Future Enhancements
- Hyperparameter tuning with GridSearchCV  
- Add XGBoost/LightGBM models  
- Deploy via **Flask/FastAPI** for API predictions  
- Build a simple **dashboard UI** for HR teams  
