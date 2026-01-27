# arXiv GraphRAG Web UI

A Chainlit-based web interface for searching and exploring arXiv research papers.

## Features

- **Semantic Search**: Find papers by meaning using vector similarity
- **Multiple Embedding Models**: Choose from nomic-embed-text-v2-moe, mxbai-embed-large, or bge-m3
- **Category Filtering**: Filter results by arXiv category (e.g., cs.AI, cs.LG, math.ST)
- **Citation Exploration**: View papers that cite or are cited by a paper
- **Paper Details**: Full paper information including abstracts

## Installation

```bash
pip install -r requirements.txt
```

## Running the UI

```bash
cd web
chainlit run app.py
```

The UI will be available at http://localhost:8000

## Configuration

The UI uses the same configuration files as the CLI scripts:

- `config/settings.yaml` - Neo4j connection settings
- `config/search.yaml` - Search model configuration

## Prerequisites

Ensure the following services are running:

1. **Neo4j**: The graph database containing papers
   - Default: bolt://localhost:7687
   - Username: neo4j
   - Password: password

2. **Ollama**: The embedding model server
   - Default: http://localhost:11434
   - Required models:
     - nomic-embed-text-v2-moe:latest
     - mxbai-embed-large:latest
     - bge-m3:latest

## Usage

### Basic Search

Simply type your query in the chat:

```
machine learning
neural networks
deep learning transformers
```

### Change Model

Click the settings icon or use the model selector:
- nomic-embed-text-v2-moe (default)
- mxbai-embed-large
- bge-m3

### Filter by Category

Use the category filter in settings:
- cs.AI - Artificial Intelligence
- cs.LG - Machine Learning
- cs.CV - Computer Vision
- math.ST - Statistics
- And more...

### Explore Citations

Click on the action buttons for each paper:
- **View Details**: Show full paper information
- **Show Papers Citing This**: Find papers that cite this one
- **Show Papers Cited**: Find papers this paper cites

## Example Queries

- "transformer architectures"
- "reinforcement learning"
- "graph neural networks"
- "attention mechanisms"
- "large language models"