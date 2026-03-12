"""
=============================================================================
Decision Support System (DSS) — Exercise Recommendation Engine
=============================================================================
Author      : AI Healthcare DSS
Version     : 1.0.0
Description : Recommends safe exercises for elderly patients based on their
              health conditions, mobility level, and pain level.
              Designed to be connected to a Flask API.
=============================================================================
"""

import pandas as pd
import os
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_PATH = os.path.join(os.path.dirname(__file__), "exercise_data.csv")

# Supported diseases and their safety rule profiles
DISEASE_RULES = {
    "Hypertension": {
        "allowed_categories": ["aerobic", "flexibility", "balance"],
        "allowed_difficulties": ["low", "moderate"],
        "avoid_high_impact": True,
        "description": "Low to moderate intensity aerobic exercise; avoid high exertion",
    },
    "Type 2 Diabetes": {
        "allowed_categories": ["aerobic", "strength", "flexibility", "balance"],
        "allowed_difficulties": ["low", "moderate"],
        "avoid_high_impact": False,
        "description": "Aerobic and light strength exercises to improve insulin sensitivity",
    },
    "Osteoarthritis": {
        "allowed_categories": ["aerobic", "flexibility", "balance", "strength"],
        "allowed_difficulties": ["low"],
        "avoid_high_impact": True,
        "description": "Low-impact only; avoid weight-bearing high-stress movements",
    },
    "Osteoporosis": {
        "allowed_categories": ["aerobic", "strength", "flexibility", "balance"],
        "allowed_difficulties": ["low", "moderate"],
        "avoid_high_impact": True,
        "description": "Avoid high-impact exercises; weight-bearing low-impact is beneficial",
    },
    "Parkinson's Disease": {
        "allowed_categories": ["balance", "flexibility", "aerobic", "strength"],
        "allowed_difficulties": ["low"],
        "avoid_high_impact": True,
        "description": "Focus on balance and mobility; slow, controlled movements preferred",
    },
}

# Difficulty scoring map (used to penalise harder exercises)
DIFFICULTY_SCORE = {"low": 10, "moderate": 6, "high": 2}

# Mobility-level score modifiers
MOBILITY_SCORE = {"high": 5, "medium": 3, "low": 1}

# Pain-level penalty modifiers (higher pain → penalise harder exercises more)
PAIN_PENALTY = {"low": 0, "medium": 3, "high": 6}


# ---------------------------------------------------------------------------
# Step 1 — Load Dataset
# ---------------------------------------------------------------------------

def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the exercise dataset from a CSV file.

    Parameters
    ----------
    path : str
        File path to exercise_data.csv

    Returns
    -------
    pd.DataFrame
        Cleaned exercise dataframe.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at the given path.
    ValueError
        If required columns are missing from the dataset.
    """
    required_columns = {
        "exercise_name", "category", "difficulty",
        "safe_for", "avoid_for", "description",
    }

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please ensure 'exercise_data.csv' is present."
        )

    df = pd.read_csv(path)

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Normalise text columns to lowercase stripped strings
    df["category"] = df["category"].str.strip().str.lower()
    df["difficulty"] = df["difficulty"].str.strip().str.lower()
    df["safe_for"] = df["safe_for"].fillna("").str.strip()
    df["avoid_for"] = df["avoid_for"].fillna("").str.strip()
    df["exercise_name"] = df["exercise_name"].str.strip()

    return df


# ---------------------------------------------------------------------------
# Step 2 — Analyse User Condition
# ---------------------------------------------------------------------------

def analyze_user_condition(
    age: int,
    disease: str,
    mobility: str,
    pain_level: str,
) -> dict:
    """
    Validate and analyse the user's health inputs, returning a structured
    condition profile used by downstream filtering and scoring steps.

    Parameters
    ----------
    age        : int   — Patient age (must be >= 18)
    disease    : str   — One of the five supported conditions
    mobility   : str   — 'low', 'medium', or 'high'
    pain_level : str   — 'low', 'medium', or 'high'

    Returns
    -------
    dict — Validated condition profile with disease rules applied.

    Raises
    ------
    ValueError  — On invalid inputs.
    """
    # --- Input validation ---
    if not isinstance(age, int) or age < 18:
        raise ValueError("Age must be an integer >= 18.")

    # Normalise casing — use title() then fix apostrophe edge case
    disease = disease.strip().title().replace("'S ", "'s ")
    if disease not in DISEASE_RULES:
        raise ValueError(
            f"Unsupported disease '{disease}'. "
            f"Supported: {list(DISEASE_RULES.keys())}"
        )

    mobility = mobility.strip().lower()
    if mobility not in MOBILITY_SCORE:
        raise ValueError(f"Mobility must be 'low', 'medium', or 'high'. Got '{mobility}'.")

    pain_level = pain_level.strip().lower()
    if pain_level not in PAIN_PENALTY:
        raise ValueError(f"Pain level must be 'low', 'medium', or 'high'. Got '{pain_level}'.")

    # --- Build condition profile ---
    rules = DISEASE_RULES[disease]

    condition_profile = {
        "age": age,
        "disease": disease,
        "mobility": mobility,
        "pain_level": pain_level,
        # Derived risk flags
        "is_elderly": age >= 65,
        "high_pain": pain_level == "high",
        "low_mobility": mobility == "low",
        # Disease safety rules
        "allowed_categories": rules["allowed_categories"],
        "allowed_difficulties": rules["allowed_difficulties"],
        "avoid_high_impact": rules["avoid_high_impact"],
        "disease_description": rules["description"],
    }

    # Extra restriction: high pain or low mobility → only 'low' difficulty
    if condition_profile["high_pain"] or condition_profile["low_mobility"]:
        condition_profile["allowed_difficulties"] = ["low"]

    return condition_profile


# ---------------------------------------------------------------------------
# Step 3 — Filter Safe Exercises
# ---------------------------------------------------------------------------

def filter_safe_exercises(
    df: pd.DataFrame,
    condition: dict,
) -> pd.DataFrame:
    """
    Filter the exercise dataset to retain only exercises that are safe
    for the user's specific disease and condition profile.

    Filtering logic
    ---------------
    1. Exercise must appear in 'safe_for' for the user's disease.
    2. Exercise must NOT appear in 'avoid_for' for the user's disease.
    3. Exercise category must be in the disease's allowed_categories.
    4. Exercise difficulty must be in the allowed_difficulties.

    Parameters
    ----------
    df        : pd.DataFrame — Full exercise dataset
    condition : dict         — Output of analyze_user_condition()

    Returns
    -------
    pd.DataFrame — Filtered exercises safe for the user.
    """
    disease = condition["disease"]
    allowed_cats = condition["allowed_categories"]
    allowed_diffs = condition["allowed_difficulties"]

    def is_safe(row: pd.Series) -> bool:
        safe_diseases = [d.strip() for d in row["safe_for"].split(",")]
        avoid_diseases = [d.strip() for d in row["avoid_for"].split(",")]

        # Must be listed as safe for this disease
        if disease not in safe_diseases:
            return False

        # Must NOT be listed as one to avoid
        if disease in avoid_diseases:
            return False

        # Category must be permitted
        if row["category"] not in allowed_cats:
            return False

        # Difficulty must be permitted
        if row["difficulty"] not in allowed_diffs:
            return False

        return True

    filtered = df[df.apply(is_safe, axis=1)].copy()
    return filtered.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 4 — Score Exercises
# ---------------------------------------------------------------------------

def score_exercises(
    filtered_df: pd.DataFrame,
    condition: dict,
) -> pd.DataFrame:
    """
    Assign a composite safety score to each exercise based on:
      • Disease compatibility  — bonus for being listed under 'safe_for'
      • Difficulty level       — lower difficulty scores higher
      • Mobility level         — low mobility boosts simpler exercises
      • Pain level             — high pain penalises moderate exercises further

    Parameters
    ----------
    filtered_df : pd.DataFrame — Pre-filtered safe exercises
    condition   : dict         — User condition profile

    Returns
    -------
    pd.DataFrame — Exercises sorted by score (descending).
    """
    if filtered_df.empty:
        return filtered_df

    mobility = condition["mobility"]
    pain = condition["pain_level"]
    disease = condition["disease"]

    def compute_score(row: pd.Series) -> float:
        score = 0.0

        # --- Disease compatibility bonus (max 20 pts) ---
        safe_list = [d.strip() for d in row["safe_for"].split(",")]
        if disease in safe_list:
            score += 20

        # --- Difficulty score (max 10 pts) ---
        score += DIFFICULTY_SCORE.get(row["difficulty"], 0)

        # --- Mobility modifier (max 5 pts) ---
        # Low mobility users benefit more from easy exercises
        if mobility == "low" and row["difficulty"] == "low":
            score += MOBILITY_SCORE["low"] + 2   # extra boost
        else:
            score += MOBILITY_SCORE.get(mobility, 0)

        # --- Pain penalty ---
        # Penalise exercises above 'low' difficulty when pain is present
        if pain != "low" and row["difficulty"] != "low":
            score -= PAIN_PENALTY.get(pain, 0)

        # --- Category affinity for specific diseases ---
        # Bonus for exercises especially beneficial for the condition
        category_affinity = {
            "Parkinson's Disease": ["balance", "flexibility"],
            "Osteoarthritis":      ["flexibility", "aerobic"],
            "Osteoporosis":        ["strength", "balance"],
            "Hypertension":        ["aerobic", "flexibility"],
            "Type 2 Diabetes":     ["aerobic", "strength"],
        }
        if row["category"] in category_affinity.get(disease, []):
            score += 5

        return round(score, 2)

    filtered_df = filtered_df.copy()
    filtered_df["score"] = filtered_df.apply(compute_score, axis=1)
    filtered_df.sort_values("score", ascending=False, inplace=True)

    return filtered_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 5 — Recommend Exercises (main entry point)
# ---------------------------------------------------------------------------

def recommend_exercises(
    age: int,
    disease: str,
    mobility: str,
    pain_level: str,
    top_n: int = 5,
    dataset_path: str = DATASET_PATH,
) -> dict:
    """
    Full pipeline: load data → analyse condition → filter → score → recommend.

    Parameters
    ----------
    age          : int — Patient age
    disease      : str — Disease name (see DISEASE_RULES for valid keys)
    mobility     : str — 'low' | 'medium' | 'high'
    pain_level   : str — 'low' | 'medium' | 'high'
    top_n        : int — Number of exercises to return (default 5)
    dataset_path : str — Path to exercise_data.csv

    Returns
    -------
    dict with keys:
        recommended_exercises : list[str]  — Top N exercise names
        details               : list[dict] — Full details per exercise
        condition_summary     : dict       — Analysed condition profile
        total_safe_found      : int        — Total safe exercises found
    """

    # Step 1: Load dataset
    df = load_dataset(dataset_path)

    # Step 2: Analyse user condition
    condition = analyze_user_condition(age, disease, mobility, pain_level)

    # Step 3: Filter safe exercises
    safe_df = filter_safe_exercises(df, condition)

    if safe_df.empty:
        return {
            "recommended_exercises": [],
            "details": [],
            "condition_summary": condition,
            "total_safe_found": 0,
            "message": (
                "No exercises found for the given conditions. "
                "Please consult a healthcare professional."
            ),
        }

    # Step 4: Score exercises
    scored_df = score_exercises(safe_df, condition)

    # Step 5: Return top N
    top_exercises = scored_df.head(top_n)

    recommended_names = top_exercises["exercise_name"].tolist()

    details = [
        {
            "exercise_name": row["exercise_name"],
            "category": row["category"],
            "difficulty": row["difficulty"],
            "score": row["score"],
            "description": row["description"],
        }
        for _, row in top_exercises.iterrows()
    ]

    return {
        "recommended_exercises": recommended_names,
        "details": details,
        "condition_summary": {
            "age": condition["age"],
            "disease": condition["disease"],
            "mobility": condition["mobility"],
            "pain_level": condition["pain_level"],
            "allowed_categories": condition["allowed_categories"],
            "allowed_difficulties": condition["allowed_difficulties"],
            "disease_guidance": condition["disease_description"],
        },
        "total_safe_found": len(safe_df),
    }


# ---------------------------------------------------------------------------
# Flask-ready adapter (import this in your Flask app)
# ---------------------------------------------------------------------------

def get_recommendations_from_request(request_data: dict) -> dict:
    """
    Thin adapter layer designed for Flask API integration.

    Usage in Flask
    --------------
    from recommendation_engine import get_recommendations_from_request

    @app.route("/recommend", methods=["POST"])
    def recommend():
        data = request.get_json()
        result = get_recommendations_from_request(data)
        return jsonify(result)

    Parameters
    ----------
    request_data : dict — JSON body from HTTP request, e.g.:
        {
            "age": 70,
            "disease": "Osteoarthritis",
            "mobility": "low",
            "pain_level": "medium"
        }

    Returns
    -------
    dict — Recommendation result or error dict.
    """
    try:
        return recommend_exercises(
            age=int(request_data["age"]),
            disease=str(request_data["disease"]),
            mobility=str(request_data["mobility"]),
            pain_level=str(request_data["pain_level"]),
        )
    except (KeyError, TypeError) as e:
        return {
            "error": f"Missing or invalid field: {e}",
            "required_fields": ["age", "disease", "mobility", "pain_level"],
        }
    except (ValueError, FileNotFoundError) as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# CLI demo — run directly to test all five diseases
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    test_cases = [
        {"age": 70, "disease": "Osteoarthritis",    "mobility": "low",    "pain_level": "medium"},
        {"age": 68, "disease": "Hypertension",       "mobility": "medium", "pain_level": "low"},
        {"age": 75, "disease": "Type 2 Diabetes",    "mobility": "medium", "pain_level": "low"},
        {"age": 72, "disease": "Osteoporosis",       "mobility": "high",   "pain_level": "low"},
        {"age": 78, "disease": "Parkinson's Disease","mobility": "low",    "pain_level": "high"},
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Test Case {i}: {case['disease']}")
        print(f"{'='*60}")
        print(f"Input : {json.dumps(case, indent=2)}")

        result = recommend_exercises(**case)

        print(f"\nOutput:")
        print(f"  Recommended Exercises : {result['recommended_exercises']}")
        print(f"  Total Safe Found      : {result['total_safe_found']}")
        print(f"  Disease Guidance      : {result['condition_summary']['disease_guidance']}")
        print(f"\n  Scored Details:")
        for ex in result["details"]:
            print(
                f"    [{ex['score']:5.1f}] {ex['exercise_name']:<30} "
                f"| {ex['category']:<12} | {ex['difficulty']}"
            )
