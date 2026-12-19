"""
Smoke test for the Streamlit app, run by the pipeline before the model is
committed. It loads tourism_project/deployment/app.py with the newly trained
model, clicks "Predict" and checks that a valid probability comes back.

If anything breaks (missing model file, a column mismatch between the app
inputs and the training data, a library version problem), the script exits
with an error and the workflow stops before pushing to main.
"""
import sys

from streamlit.testing.v1 import AppTest

APP_PATH = "tourism_project/deployment/app.py"


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    sys.exit(1)


# 1. The app must start without errors (this also loads the model)
at = AppTest.from_file(APP_PATH, default_timeout=120).run()
if at.exception:
    fail(f"App raised an error on start-up: {at.exception}")
print("[OK] App starts and loads the model")

# 2. Clicking Predict must return a probability between 0% and 100%
at.button[0].click().run()
if at.exception:
    fail(f"App raised an error on Predict: {at.exception}")
if not at.metric:
    fail("No prediction was shown after clicking Predict")
probability = float(at.metric[0].value.rstrip("%")) / 100
if not 0.0 <= probability <= 1.0:
    fail(f"Probability out of range: {probability}")
print(f"[OK] Default customer scored: {probability:.1%}")

# 3. Changing an input must change the prediction (the inputs reach the model)
passport = next(s for s in at.selectbox if "passport" in s.label.lower())
passport.set_value("No").run()
at.button[0].click().run()
new_probability = float(at.metric[0].value.rstrip("%")) / 100
if new_probability == probability:
    fail("Prediction did not change when the passport input changed")
print(f"[OK] Same customer without a passport: {new_probability:.1%}")

print("\nAll app smoke tests passed.")
