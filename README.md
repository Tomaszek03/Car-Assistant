# Vehicle RAG preparation pipeline

## Files
- `src/prepareRecords.py` — reads the cleaned CSV and exports one semantic text document plus scalar metadata per row to `artifacts/vehicle_records.jsonl`.
- `src/buildVectorDb.py` — creates embeddings with Sentence Transformers and persists them in ChromaDB.
- `src/verifySearch.py` — runs example semantic searches, including an exact metadata-filtered example, and prints retrieved documents, metadata, and distances.
- `data/50_test_questions_reference_answers.csv` — 50 dataset-grounded evaluation questions, reference answers, and provenance/filter notes.
- `src/baseline/`, `src/basic_rag/`, `src/advanced_rag/` — the three compared assistant variants.
- `src/experiment.py` — shared runner that asks a variant all 50 test questions and saves the answers and retrieved contexts to `artifacts/<variant>_results.csv`.
- `app/app.py` — Streamlit web UI (Car Assistant) for the Advanced RAG variant; `app/assets/background.jpg` is its background image.
- `requirements.txt` — Python dependencies.
- `report_notes.md` — report-ready methodology and explanation.

## Run (Python 3.10–3.12 recommended)
The source dataset should be at `data/Fuel_Consumption_2000-2022.csv`. Run these commands from the project root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python -m src.dataPreparation
python -m src.prepareRecords
python -m src.buildVectorDb
python -m src.verifySearch
```

The first embedding-model run downloads `sentence-transformers/all-MiniLM-L6-v2` and therefore requires internet access. Later runs can use the local model cache. ChromaDB and generated files are stored under `artifacts/`.

## Running the experiments
Requires a running Ollama server with `qwen3:1.7b` pulled.

```bash
python runBaseline.py
python runBasicRAG.py
python runAdvancedRAG.py
```

Quick checks of Advanced RAG components:

```bash
python -m src.advanced_rag.test.testQueryExtractor   # criteria / filters, no LLM
python -m src.advanced_rag.test.testVehicleMatching  # comparison retrieval, no LLM
python -m src.advanced_rag.test.testAdvancedRAG      # end-to-end, needs Ollama
```

## Web UI (Car Assistant)
A simple local Streamlit interface for the Advanced RAG variant. Prerequisites: dependencies installed (`pip install -r requirements.txt`, includes `streamlit`), the vector database built (`python -m src.buildVectorDb`) and a running Ollama server with `qwen3:1.7b` pulled.

Launch from the project root:

```bash
streamlit run app/app.py
```

Streamlit opens the app in the browser (by default http://localhost:8501). Then:
1. Type a question, e.g. *"Can you suggest a 2015 wagon with combined consumption under 6 L/100 km?"* or *"Which has lower CO2 emissions: a 2009 Porsche Cayenne Turbo or a 2022 Volvo XC90 T6 AWD?"* (in comparisons, start each vehicle with its model year).
2. Click **Generate answer**. The answer appears in the **Answer** section.
3. Expand **Why this answer?** to see the question type, extracted criteria, compared metrics and results, retrieved records and timings.

Every query is appended to `artifacts/app_queries.csv` (question, answer, status, message, criteria, retrieved record ids, comparison, timings, error). The first query loads the embedding model and may take a while.

## Advanced RAG
- **Recommendations:** `QueryExtractor.extract` finds criteria (year, class, engine size, cylinders, gearbox, consumption/CO2 limits), `build_where` turns them into a ChromaDB filter and semantic search runs only on the matching records.
- **Comparisons:** `QueryExtractor.extract_comparison` splits the question into vehicle mentions (each starts with a model year) and detects the compared metrics. `VehicleMatcher` scores records of that year by base model name, make, variant words, engine size and gearbox, and picks the best one. The values are compared in Python and the LLM only phrases the answer.

## Important methodological notes
- A CSV row is treated as one vehicle configuration. The same year/make/model can occur more than once because transmission/fuel/configuration differs.
- Metadata stores the dataset's fuel code (e.g. `X`, `Z`, `E`, `D`, `N`) as-is; do not interpret codes unless the dataset's own documentation is included in the experiment.
- Semantic retrieval is not a substitute for exact numeric filtering/aggregation. For questions asking for counts, means, minima, or comparisons, use pandas/structured queries against the source data or retrieve candidate rows and calculate from them. A vector database alone does not guarantee exact aggregate answers.
- The test set's reference answers are generated from the supplied cleaned CSV, not guessed from general vehicle knowledge. Keep all three experimental variants on the same 50 questions.
