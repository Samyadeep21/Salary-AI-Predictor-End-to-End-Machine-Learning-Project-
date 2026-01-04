# 💰 Salary AI Predictor (End-to-End Machine Learning Project)

An interactive Data Science application that predicts employee salaries based on years of experience using a Linear Regression model. This project demonstrates the full lifecycle of a machine learning project: from data generation and cleaning to model training and deployment via a web dashboard.

---

## 📂 Project Structure
- `dataset.py`: Script for generating the synthetic dataset and CSV creation.
- `linear_reg.py`: The core Machine Learning script for training and visualization.
- `app.py`: The interactive Streamlit web application.
- `expeience_salary.csv`: The dataset containing experience and salary records.

---

## 🛠️ Technical Implementation

### 1. Data Processing
Used **Pandas** and **NumPy** to handle data structures.
- Managed 1D and 2D arrays for Scikit-Learn compatibility.
- Handled file I/O operations with relative pathing for portability.

### 2. Machine Learning Model
- **Algorithm**: Linear Regression ($y = mx + b$).
- **Library**: `sklearn.linear_model`.
- **Training**: Used `model.fit(X, y)` to calculate the optimal slope (coefficient) and intercept.
- **Evaluation**: Integrated `train_test_split` from `sklearn.model_selection` to prepare the model for real-world testing.

### 3. Web Dashboard (Streamlit)
- Developed a UI with a **sidebar slider** for real-time user inputs.
- Implemented **Model Statistics** display (Slope/Intercept) using `st.columns` and `st.metric`.
- Integrated a **Dynamic Progress Bar** to visualize salary scaling.

---

## 🔧 Challenges & Solutions (Debugging Highlights)
During development, I successfully resolved several critical technical bottlenecks that are common in production environments:

* **Pathing Errors**: Resolved `FileNotFoundError` by implementing robust relative paths to ensure the script runs regardless of the workspace root.
* **Type Management**: Fixed `TypeError: type numpy.ndarray doesn't define __round__ method` by correctly indexing into Scikit-Learn's attribute arrays before applying formatting.
* **Library Optimization**: Corrected `AttributeError` in Matplotlib by streamlining imports and removing redundant `pyplot` calls, leading to cleaner and faster rendering.
* **Import Logic**: Resolved `ImportError` by correctly mapping sub-modules within the `sklearn` ecosystem (e.g., moving `LinearRegression` from `model_selection` to `linear_model`).

---

## 📊 Visualizations
The app provides a dual-view visualization:
1.  **Scatter Plot**: Shows the distribution of actual historical data.
2.  **Regression Line**: Displays the "Best Fit" line predicted by the AI.
3.  **Active Prediction Point**: A dynamic green marker that follows the user's input on the graph.

## 📊 Results

Below are the outputs of the trained model and the interactive application:

### Interactive Dashboard
This image shows the Streamlit interface with the salary prediction slider and the dynamic progress bar.
![Dashboard Output](./screenshots/app1_main.png)

The dashboard allows users to adjust experience levels and see the predicted salary instantly.
![App Screenshot](./screenshots/app2_main.png)

This image shows the Streamlit interface with the salary prediction slider salary changes on changing the years of experience.
![Dashboard Output](./screenshots/app3_main.png)

### Model Analysis
The following plot shows the regression line ($y = mx + b$) calculated by the model against the actual dataset distribution.
![Plot Screenshot](./screenshots/model_plot.png)

---

## 🎓 Summary
This project showcases my ability to:

Write clean, modular, and well-documented Python code.

Bridge the gap between Mathematical Modeling and User Experience.

Debug complex library-specific errors efficiently.

Present data insights through interactive web technologies.