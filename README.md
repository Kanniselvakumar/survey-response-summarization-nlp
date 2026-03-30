# Survey Response Summarization using NLP

This project analyzes open-ended survey and review responses with NLP and now includes a deployable Streamlit app for interactive use on Render.

## What It Does

- Cleans and preprocesses survey text
- Performs sentiment analysis with TextBlob
- Extracts aspect-level sentiment from review text
- Identifies top keywords with TF-IDF
- Discovers topics with LDA
- Generates word clouds and an executive summary
- Lets users download the enriched results as CSV and text files

## Project Files

- `Project.ipynb`: original notebook workflow
- `analysis_engine.py`: reusable analysis logic extracted for deployment
- `app.py`: Streamlit web app
- `render.yaml`: Render Blueprint config
- `requirements.txt`: Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit URL shown in your terminal and upload a CSV file.

## Deploy To Render

This repository is now structured for a Render web service.

1. Push the project to GitHub.
2. In Render, create a new Blueprint or Web Service from the repo.
3. Render will use `render.yaml` automatically, or use these values manually:

```text
Build Command: pip install -r requirements.txt
Start Command: streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

4. Deploy and open the generated service URL.

## Expected Input

Upload a CSV with at least one text column containing survey responses or reviews.

Optional columns:

- rating or score
- hotel or property name
- location or city
- aspect ratings such as `Value`, `Service`, `Room`, `Cleanliness`, or `Sleep Quality`
