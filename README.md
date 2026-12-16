# Kómek — Student Final Grade Forecast
Intro to ML · Team 18 · KBTU. Streamlit app that loads the saved SVR model (model.joblib) and predicts G3 (0–20).

## Files
- app.py — the website (EN / RU / KZ, light / dark theme)
- features.py — same preprocessing as the notebook (total_alc, log1p absences, one-hot)
- texts.py — all texts in 3 languages
- style.css — design (light / dark colors, animations)
- model.joblib — saved Pipeline(StandardScaler + SVR rbf C=1). Test: RMSE 2.389, MAE 1.911, R² 0.304
- train_model.py — makes model.joblib again (only if needed)
- requirements.txt, .streamlit/config.toml

## Run on laptop (backup for the exam, Windows)
pip install -r requirements.txt
python -m streamlit run app.py

## Deploy
1. Upload ALL files (with the .streamlit folder) to a public GitHub repo.
2. share.streamlit.io → Create app → choose repo, file app.py → Deploy.
3. If you see an error about scikit-learn version (1.7.2), run `python train_model.py` on your laptop
   with the same scikit-learn version (1.7.2) as in requirements.txt and upload the new model.joblib.
