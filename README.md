# Employee Promotion Prediction

An end-to-end Machine Learning web application that predicts whether an employee is likely to be promoted based on employee-related factors such as department, education, experience, training, performance, and other relevant attributes.

##  Live Demo

🔗 **Live Application:** https://employee-promotion-prediction-spev.onrender.com

🔗 **GitHub Repository:**https://github.com/saranyatripurari/employee-promotion-prediction

##  Project Overview

Employee promotion decisions can depend on multiple factors such as performance, experience, training, awards, and previous achievements.

This project uses Machine Learning to predict an employee's promotion outcome from the provided employee information.

The trained ML model is integrated into a Flask web application where users can enter employee details and receive a prediction through an interactive web interface.

##  Features

- Employee promotion prediction using Machine Learning
- Interactive web-based prediction form
- Employee information input
- Data preprocessing using Scikit-learn
- Trained ML pipeline saved using Joblib
- Flask backend for prediction
- Responsive HTML/CSS interface
- Real-time prediction results
- Deployed online using Render

##  Machine Learning

The project uses a Scikit-learn machine learning pipeline that includes preprocessing techniques such as:

- Handling missing values
- Numerical feature preprocessing
- Categorical feature encoding
- Feature scaling
- Machine Learning classification

The trained pipeline is stored as:

`employee_promotion_model.pkl`

The saved model is loaded directly by the Flask application to generate predictions.

##  Tech Stack

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Joblib

### Backend
- Flask

### Frontend
- HTML5
- CSS3
- JavaScript


##  Project Structure

```text
Employee_Promotion_Prediction/
│
├── static/
│   └── style.css
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── app.py
├── employee_promotion_model.pkl
├── train_model.py
├── requirements.txt
├── Procfile
├── .python-version
├── .gitignore
└── README.md

⚙️ How to Run Locally
1. Clone the repository
git clone https://github.com/saranyatripurari/employee-promotion-prediction.git
2. Navigate to the project
cd employee-promotion-prediction
3. Create a virtual environment
python -m venv venv
4. Activate the virtual environment

Windows:

venv\Scripts\activate
5. Install dependencies
pip install -r requirements.txt
6. Run the application
python app.py
7. Open in browser
http://127.0.0.1:5000

## Author

Saranya Tripurari

Email: saranyatripurari@gmail.com

GitHub:
https://github.com/saranyatripurari

LinkedIn:
https://www.linkedin.com/in/saranyatripurari