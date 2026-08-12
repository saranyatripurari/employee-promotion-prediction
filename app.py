# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request, jsonify
import pandas as pd
# pyrefly: ignore [missing-import]
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load complete Scikit-Learn Pipeline (Preprocessor + Calibrated Model)
model = joblib.load("employee_promotion_model.pkl")

# ------------------------------------------------------------------------------
# Calibrated Decision Threshold (will be updated after retraining)
# ------------------------------------------------------------------------------
PROMOTION_THRESHOLD = 0.7062

# ------------------------------------------------------------------------------
# Dataset validation rules (ALL 11 features from dataset)
# Values must match EXACT dataset format (lowercase gender, lowercase recruitment)
# ------------------------------------------------------------------------------
VALID_CATEGORIES = {
    "department": ["Analytics", "Finance", "HR", "Legal", "Operations",
                   "Procurement", "R&D", "Sales & Marketing", "Technology"],
    "region": [f"region_{i}" for i in range(1, 35)],
    "education": ["Bachelor's", "Below Secondary", "Master's & above"],
    "gender": ["m", "f"],
    "recruitment_channel": ["other", "sourcing", "referred"]
}

VALIDATION_RULES = {
    "age":                   {"min": 20,  "max": 60},
    "no_of_trainings":       {"min": 1,   "max": 5},
    "previous_year_rating":  {"min": 1.0, "max": 5.0},
    "length_of_service":     {"min": 1,   "max": 37},
    "avg_training_score":    {"min": 39,  "max": 99},
}


def predict_promotion(employee_data):
    """
    Centralized prediction function.
    Feeds raw structured inputs directly through the loaded ML Pipeline.
    Evaluates prediction using calibrated decision threshold.
    """
    # Build DataFrame matching exact dataset features (11 features)
    raw_df = pd.DataFrame([{
        "department":           employee_data.get("department"),
        "region":               employee_data.get("region"),
        "education":            employee_data.get("education"),
        "gender":               employee_data.get("gender"),
        "recruitment_channel":  employee_data.get("recruitment_channel"),
        "no_of_trainings":      int(employee_data.get("no_of_trainings")),
        "age":                  int(employee_data.get("age")),
        "previous_year_rating": float(employee_data.get("previous_year_rating")),
        "length_of_service":    int(employee_data.get("length_of_service")),
        "awards_won?":          int(employee_data.get("awards_won")),
        "avg_training_score":   int(employee_data.get("avg_training_score")),
    }])

    # Calculate prediction probability using positive class index
    classes = list(model.classes_)
    pos_index = classes.index(1) if 1 in classes else 1
    
    probas = model.predict_proba(raw_df)[0]
    prom_probability = float(probas[pos_index])
    
    # Compare with optimal calibrated threshold
    prediction = 1 if prom_probability >= PROMOTION_THRESHOLD else 0

    # Build human-friendly display labels
    gender_display = "Male" if employee_data.get("gender") == "m" else "Female"
    rec_display = employee_data.get("recruitment_channel", "").capitalize()

    return {
        "prediction":  prediction,
        "result_text": "PROMOTED" if prediction == 1 else "NOT PROMOTED",
        "input_summary": {
            "department":           employee_data.get("department"),
            "region":               employee_data.get("region"),
            "education":            employee_data.get("education"),
            "gender":               gender_display,
            "recruitment_channel":  rec_display,
            "no_of_trainings":      int(employee_data.get("no_of_trainings")),
            "age":                  int(employee_data.get("age")),
            "previous_year_rating": float(employee_data.get("previous_year_rating")),
            "length_of_service":    int(employee_data.get("length_of_service")),
            "awards_won":           int(employee_data.get("awards_won")),
            "avg_training_score":   int(employee_data.get("avg_training_score")),
        }
    }


@app.route("/")
def home():
    """Render the home page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle form submission and make predictions."""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No data received."}), 400

        errors = []

        # -- Map user-friendly values to dataset-native format ------------------
        # Gender: form sends "Male"/"Female", dataset uses "m"/"f"
        gender_raw = data.get("gender", "")
        if gender_raw == "Male":
            data["gender"] = "m"
        elif gender_raw == "Female":
            data["gender"] = "f"

        # Recruitment channel: form sends "Other"/"Sourcing"/"Referred",
        # dataset uses "other"/"sourcing"/"referred"
        rec_raw = data.get("recruitment_channel", "")
        data["recruitment_channel"] = rec_raw.lower() if rec_raw else ""

        # -- Validate categorical fields ----------------------------------------
        for field, valid_options in VALID_CATEGORIES.items():
            val = data.get(field)
            if not val or val not in valid_options:
                # Use user-friendly label in error message
                display_val = gender_raw if field == "gender" else (rec_raw if field == "recruitment_channel" else val)
                errors.append(f"Invalid {field}: '{display_val}'.")

        # -- Validate numerical fields ------------------------------------------
        numerical_values = {}
        for field, rules in VALIDATION_RULES.items():
            raw = data.get(field)
            if raw is None or str(raw).strip() == "":
                errors.append(f"'{field}' is required.")
                continue
            try:
                val = float(raw)
                if val < rules["min"] or val > rules["max"]:
                    errors.append(
                        f"'{field}' must be between {rules['min']} and {rules['max']}. Got {val}."
                    )
                else:
                    numerical_values[field] = val
            except (ValueError, TypeError):
                errors.append(f"'{field}' must be a number.")

        # -- Validate awards_won ------------------------------------------------
        try:
            awards = int(data.get("awards_won", -1))
            if awards not in (0, 1):
                errors.append("'awards_won' must be 0 or 1.")
        except (ValueError, TypeError):
            errors.append("'awards_won' must be 0 or 1.")

        # -- Age vs Length of Service Validation -------------------------------
        if "age" in numerical_values and "length_of_service" in numerical_values:
            age_val_chk = int(numerical_values["age"])
            service_val_chk = int(numerical_values["length_of_service"])
            if service_val_chk >= age_val_chk:
                errors.append(
                    f"Length of service ({service_val_chk} yrs) cannot be equal to or greater than age ({age_val_chk} yrs)."
                )
            elif (age_val_chk - service_val_chk) < 15:
                errors.append(
                    f"Length of service ({service_val_chk} yrs) is impossible for age ({age_val_chk} yrs). Minimum working age is 15."
                )

        if errors:
            return jsonify({"error": " | ".join(errors)}), 400

        # -- Execute centralized prediction ------------------------------------
        result = predict_promotion(data)
        return jsonify(result)

    except Exception as e:
        print("Error during prediction:", str(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
