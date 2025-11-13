# Dashboard Streamlit App

This Streamlit app provides an interactive pipeline to load, clean, perform EDA, run simple clustering (KMeans), and export results using the dataset provided in `dashbaord/dataset/22070521075_CA1_EDA_RawDataset.csv`.

How to run (Windows PowerShell):

1. Create a virtual environment and install requirements:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

2. Start the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

Notes:
- The app uses a sidebar flow: Load -> Clean & Preprocess -> EDA -> Clustering & ML -> Export Results.
- The default CSV path is `dashbaord/dataset/22070521075_CA1_EDA_RawDataset.csv`. Adjust the path in the sidebar if your working directory differs.
