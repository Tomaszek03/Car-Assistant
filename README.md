# Car Assistant

A vehicle recommendation and comparison assistant powered by Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG).

The application uses a dataset of vehicle specifications and fuel consumption data from 2000–2022 to provide recommendations based on user-defined criteria and compare selected vehicles in terms of fuel consumption and CO₂ emissions.
## Features

- **Vehicle recommendations** – suggests vehicles based on criteria such as model year, vehicle class, engine size, transmission and fuel consumption.
- **Vehicle comparisons** – compares selected vehicles using structured dataset information, including fuel consumption and CO₂ emissions.
- **Explainable AI (XAI)** – provides additional information about the criteria, retrieved records and reasoning behind generated answers.
- **Three RAG approaches** – includes Baseline, Basic RAG and Advanced RAG implementations.

## RAG Approaches

The project implements three approaches with increasing levels of retrieval and processing complexity:

- **Baseline** – uses an LLM without retrieving information from the dataset.
- **Basic RAG** – retrieves relevant vehicle records using semantic similarity search and uses them as context for the LLM.
- **Advanced RAG** – extends Basic RAG with metadata filtering for recommendations and dedicated vehicle matching with deterministic Python-based calculations for comparisons.

The application uses the Advanced RAG approach. All three variants can also be executed independently from the command line for experimentation and evaluation.

## Application

![Car Assistant application](resources/car-assistant.png)

## Tech Stack

- **Python** – core application logic
- **Streamlit** – web interface
- **Ollama (Qwen3 1.7B)** – local LLM inference
- **ChromaDB** – vector database
- **Sentence Transformers (all-MiniLM-L6-v2)** – text embeddings
- **Pandas** – data processing and structured comparisons

## Getting Started

### Prerequisites

- Python 3.10–3.12
- [Ollama](https://ollama.com/) installed and running
- `qwen3:1.7b` model downloaded

### Installation

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/Tomaszek03/Car-Assistant.git
cd CarAssistant
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Data Preparation

Download the dataset from [Kaggle – Fuel Consumption 2000–2022](https://www.kaggle.com/datasets/ahmettyilmazz/fuel-consumption) and place it in the `data/` directory.

Make sure the downloaded CSV file is named `Fuel_Consumption_2000-2022.csv`, as expected by the data preparation script.

Run the following commands to clean the dataset, prepare records and build the vector database:

```bash
python -m src.dataPreparation
python -m src.prepareRecords
python -m src.buildVectorDb
```

The data preparation script generates `Fuel_Consumption_2000-2022_cleaned.csv`. The first run of the embedding model downloads `all-MiniLM-L6-v2` and requires an internet connection.
### Running the Application

Make sure Ollama is running and the required model is available:

```bash
ollama pull qwen3:1.7b
```

Start the Streamlit application:

```bash
streamlit run app/app.py
```

The application will be available at:

`http://localhost:8501`

## Project Structure

```text
CarAssistant/
├── app/                  # Streamlit web application
│   └── assets/           # Application assets
├── data/                 # Source dataset and evaluation data
├── artifacts/            # Vector database and generated results
├── src/
│   ├── baseline/         # Baseline implementation
│   ├── basic_rag/        # Basic RAG implementation
│   ├── advanced_rag/     # Advanced RAG implementation
│   ├── prepareRecords.py # Dataset preparation for RAG
│   ├── buildVectorDb.py  # Vector database creation
│   └── experiment.py     # Evaluation experiment runner
├── requirements.txt
└── README.md
```