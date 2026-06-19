# Graduate Employability Predictor - Fuzzy Logic System

A Streamlit-based application that predicts graduate employability using fuzzy logic and Fuzzy C-Means clustering. This system evaluates employment prospects based on academic performance, family income, faculty, program level, and employment sector.

## Features

- **Fuzzy Logic Inference**: Uses membership functions and fuzzy rules to predict employability scores
- **Interactive Dashboard**: Streamlit-based UI for real-time predictions
- **Fuzzy C-Means Clustering**: Data-driven segmentation of graduate profiles
- **Membership Function Visualization**: Visual representation of fuzzy sets
- **Performance Metrics**: RMSE, MAE, and R² evaluation
- **Heatmap Analysis**: Continuous surface plot of employability scores

## Input Variables

### Antecedents (Inputs)
- **CGPA** (2.0–4.0): Academic performance
- **Family Income** (RM 500–20,000): Socioeconomic factor
- **Program Level**: Diploma, Degree, Masters, PhD
- **Faculty**: Engineering, ICT, Economics, Arts
- **Employment Sector**: Private, Public, NGO, GLC

### Consequent (Output)
- **Employability** (0–100): Predicted employment likelihood
  - Low: < 40
  - Medium: 40–70
  - High: 70–85
  - Very High: ≥ 85

## Fuzzy Membership Functions

### CGPA
- Poor: [2.0, 2.0, 2.5]
- Average: [2.3, 2.5, 2.8, 3.0]
- Good: [2.8, 3.0, 3.4, 3.6]
- Excellent: [3.4, 4.0, 4.0]

### Family Income
- Low: [500, 1500, 3000]
- Moderate: [2500, 4000, 6000, 8000]
- High: [6000, 9000, 20000, 20000]

## Fuzzy Rules

The system uses 14 inference rules combining:
- Knowledge-driven expert rules (CGPA + Income combinations)
- Program-level influence rules
- General CGPA fallback rules
- Fallback rules for missing combinations

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run fuzzy_app.py
```

Then open your browser to `http://localhost:8501`

## Application Structure

1. **Data Loading**: Embedded CSV with 6 sample graduates
2. **Fuzzy System Setup**: Define antecedents, consequents, and membership functions
3. **Rule Definition**: 14 fuzzy inference rules
4. **Interactive Prediction**: Real-time employability computation
5. **Visualization**: Membership functions and clustering plots
6. **Fuzzy C-Means**: 3-cluster data-driven segmentation
7. **Performance Evaluation**: RMSE, MAE, R² metrics
8. **Agent Memory**: Experience log tracking system adjustments

## Key Adjustments

- **Faculty Weights**: Engineering (1.0) > ICT (0.9) > Economics (0.85) > Arts (0.75)
- **Sector Weights**: Private (1.0) > Public (0.9) > GLC (0.85) > NGO (0.8)
- **Income Capping**: RM 500–20,000 (bounded)
- **Program Levels**: Numeric mapping (Diploma=0, Degree=1, Masters=2, PhD=3)

## Sample Output

The application predicts employability for test cases:

| CGPA | Income | Program | Faculty | Sector | Score |
|------|--------|---------|---------|--------|-------|
| 3.2  | 2500   | Degree  | Engineering | Private | 84.2 |
| 2.3  | 1500   | Diploma | Arts | NGO | 42.1 |
| 3.8  | 12000  | Masters | ICT | GLC | 88.5 |

## Project Sections

### Step 1-3: Fuzzy System Foundation
- Define fuzzy variables and membership functions
- Establish fuzzy control rules

### Step 4: Interactive Prediction
- User inputs via Streamlit sliders and dropdowns
- Real-time fuzzy inference engine computation

### Step 5: Data-Driven Clustering
- Fuzzy C-Means algorithm on 3 features
- Partition coefficient (FPC) evaluation

### Step 6: Integration & Testing
- Batch prediction on sample students
- Comparison plots and visualizations

### Step 7: Performance Evaluation
- RMSE, MAE, R² metrics
- Best/worst case analysis

### Step 8: Agentic Memory
- Experience log tracking
- System adjustment history

## Technical Stack

- **Python 3.8+**
- **Streamlit**: Interactive UI framework
- **scikit-fuzzy**: Fuzzy logic implementation
- **NumPy/Pandas**: Data manipulation
- **Matplotlib**: Visualization

## Future Enhancements

- [ ] Export predictions to CSV
- [ ] Add more faculties and sectors
- [ ] Dynamic rule tuning based on user feedback
- [ ] Database integration for historical data
- [ ] Advanced visualization (3D plots, sunburst charts)
- [ ] Mobile-responsive interface

## License

Open source - free to use and modify

## Author

nenaz08

---

**Disclaimer**: This is a demonstration fuzzy logic system for educational purposes. Actual employability depends on many more factors beyond those included in this model.