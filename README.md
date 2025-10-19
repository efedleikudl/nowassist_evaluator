# Now Assist Evaluator

A comprehensive, production-ready evaluation framework for AI-generated text quality assessment across multiple dimensions. This tool provides standardized, confidence-quantified scoring for AI responses in German and English, specifically designed for ServiceNow Now Assist evaluations.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Command Line Interface](#command-line-interface)
  - [Graphical User Interface](#graphical-user-interface)
  - [Programmatic Usage](#programmatic-usage)
- [Evaluation Methodology](#evaluation-methodology)
- [Output Formats](#output-formats)
- [Task Types](#task-types)
- [Quality Assurance](#quality-assurance)
- [Performance Considerations](#performance-considerations)
- [Troubleshooting](#troubleshooting)

## Overview

The Now Assist Evaluator implements a multi-tier evaluation framework that assesses AI-generated responses across four key dimensions:

1. **Semantic Similarity** - Contextual meaning preservation using BERTScore and TF-IDF
2. **Pragmatic Consistency** - Factual accuracy and logical coherence via Natural Language Inference (NLI)
3. **Lexical Overlap** - Surface-level similarity using ROUGE and BLEU metrics
4. **Structural Compliance** - Task-specific format and completeness requirements

The framework produces a **Composite Quality Index (CQI)** score with confidence quantification, enabling reliable automated evaluation of AI text generation systems.

## Features

### Core Capabilities
- **Multi-dimensional evaluation** across semantic, pragmatic, lexical, and structural tiers
- **Confidence quantification** for all metrics and composite scores
- **Reference quality assessment** with standardized A/B/C/F grading
- **GPU acceleration** support for transformer models
- **Multilingual support** (German/English) with language-specific optimizations
- **Task-specific evaluation** for summaries, emails, and knowledge base articles
- **Flexible output formats** (detailed JSON, flat CSV, tiers CSV)

### Advanced Features
- **Ensemble reference selection** for improved evaluation stability
- **Double jeopardy avoidance** in penalty systems
- **Chunked NLI analysis** for handling long texts
- **Quality warnings** and evaluation confidence levels
- **Task-specific weighting** schemes for different content types

## Architecture

```
nowassist_evaluator/
├── README.md                      # This documentation
├── main.py                        # CLI entry point
├── nowassist_ui.py               # GUI application
├── config.json                    # Configuration file
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore patterns
├── nowassist/                     # Main package
│   ├── __init__.py
│   ├── cli.py                    # CLI implementation
│   ├── config/                   # Configuration handling
│   ├── evaluation/               # Core evaluation logic
│   │   ├── evaluator.py         # Main evaluator class
│   │   ├── reference_selector.py # Reference quality assessment
│   │   └── metrics/             # Metric calculations
│   └── utils/                   # Utility functions
├── input_data/                   # Sample input files
│   ├── ai_response.txt          # Example AI response
│   ├── email_draft.txt          # Example email draft
│   └── anonymized_cases.csv     # Example case data
└── output/                      # Generated results (created automatically)
    ├── results.csv              # Main results
    ├── results_flat.csv         # Flattened results
    └── results_tiers.csv        # Per-tier results
```


## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended for performance)
- At least 8GB RAM (16GB recommended for GPU usage)

### Dependencies Installation

1. **Clone or download** the project to your local machine
2. **Install required dependencies**:

```bash
pip install -r requirements.txt
```

### Key Dependencies
- `transformers` - Hugging Face transformers library for NLI and BERTScore
- `torch` - PyTorch for GPU acceleration
- `bert-score` - Contextualized similarity metrics
- `rouge-score` - ROUGE evaluation metrics
- `sacrebleu` - BLEU score computation
- `scikit-learn` - TF-IDF vectorization and cosine similarity
- `nltk` - Natural language processing utilities
- `pandas` - Data manipulation and CSV handling

### NLTK Data Download
The system will automatically download required NLTK data (punkt tokenizer, stopwords) on first run.

## Configuration

The evaluation framework is controlled via `config.json`, which defines:

### Reference Selection Settings
```json
"reference_selection": {
    "strategy": "quality_weighted",
    "min_length": 50,
    "quality_grades": {
        "A": { "min_length": 500, "confidence": 0.9 },
        "B": { "min_length": 200, "confidence": 0.75 },
        "C": { "min_length": 50, "confidence": 0.5 },
        "F": { "confidence": 0.1 }
    }
}
```

### Evaluation Tiers and Weights
```json
"evaluation_tiers": {
    "semantic": { "task_weights": { "summary": 0.35, "email": 0.30, "kb": 0.30 } },
    "pragmatic": { "task_weights": { "summary": 0.40, "email": 0.30, "kb": 0.45 } },
    "lexical": { "task_weights": { "summary": 0.05, "email": 0.10, "kb": 0.05 } },
    "structural": { "task_weights": { "summary": 0.20, "email": 0.30, "kb": 0.20 } }
}
```

### NLI Model Configuration
```json
"nli_settings": {
    "model": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "chunk_size": 400,
    "max_input_length": 350,
    "contradiction_threshold": 0.6,
    "entailment_threshold": 0.4
}
```

### Task-Specific Settings
The configuration includes specific parameters for each task type (summary, email, kb) including optimal word ranges, required sections, and formatting requirements.

## Usage

### Command Line Interface

The primary entry point is through `main.py`:

```bash
python main.py \
    --cases-csv input_data/cases.csv \
    --case-id "CS4134184" \
    --generated input_data/ai_response.txt \
    --task email \
    --config config.json \
    --output-csv results.csv \
    --sn-model-tag "Azure ChatGPT"
```

**Required Parameters:**
- `--cases-csv`: Path to CSV file containing case data
- `--case-id`: Specific case ID to evaluate
- `--generated`: Path to file containing AI-generated text
- `--task`: Task type (`summary`, `email`, or `kb`)

**Optional Parameters:**
- `--draft`: Path to email draft file (for email tasks only)
- `--config`: Configuration file path (default: `config.json`)
- `--output-csv`: Output CSV file path (default: `results.csv`)
- `--sn-model-tag`: Model identifier for tracking (default: "Azure ChatGPT")

### Graphical User Interface

Launch the GUI application:

```bash
python nowassist_ui.py
```

The GUI provides:
- **File selection** for configuration, cases CSV, and output location
- **Text input areas** for AI responses and email drafts
- **Task selection** radio buttons
- **Progress tracking** with status updates
- **Results display** with detailed metrics

### Programmatic Usage

```python
from nowassist import NowAssistEvaluator

# Initialize evaluator
evaluator = NowAssistEvaluator("config.json")

# Run evaluation
results = evaluator.evaluate(
    csv_path="cases.csv",
    case_id="CS4134184", 
    generated_file="ai_response.txt",
    task="email",
    sn_model_tag="Azure ChatGPT"
)

# Save results
evaluator.save_results(results, "results.csv")
evaluator.save_results_flat(results, "results_flat.csv")
evaluator.save_tiers_long(results, "results_tiers.csv")

# Access scores
final_cqi = results['final_cqi']
confidence_level = results['confidence_level']
tier_scores = results['tier_results']
```

## Evaluation Methodology

### Multi-Tier Evaluation Framework

The evaluation system employs a four-tier approach:

#### 1. Semantic Tier
- **Primary Method**: BERTScore using multilingual BERT embeddings
- **Backup Method**: TF-IDF cosine similarity
- **Confidence**: Based on method agreement and model uncertainty
- **Purpose**: Captures contextual meaning preservation

#### 2. Pragmatic Tier  
- **Method**: Natural Language Inference (NLI) using mDeBERTa-v3-base-xnli
- **Process**: Chunked analysis to handle long texts
- **Confidence**: Signal strength and cross-chunk consistency
- **Purpose**: Detects factual contradictions and logical inconsistencies

#### 3. Lexical Tier
- **Metrics**: ROUGE-1, ROUGE-2, ROUGE-L, BLEU
- **Confidence**: Based on score variance across metrics
- **Purpose**: Measures surface-level text overlap

#### 4. Structural Tier
- **Task-Specific Rules**: Word counts, formatting, required sections
- **Email-Specific**: Greetings, closings, subject line analysis
- **KB-Specific**: Problem/solution structure detection
- **Purpose**: Ensures format compliance and completeness

### Composite Quality Index (CQI) Calculation

The final CQI is computed using confidence-weighted averaging:

```
CQI = Σ(weight_i × confidence_i × score_i) / Σ(weight_i × confidence_i) - penalties
```

Where:
- `weight_i` = task-specific weight for tier i
- `confidence_i` = confidence score for tier i  
- `score_i` = normalized score for tier i
- `penalties` = contradiction and low-entailment penalties

### Reference Quality Grading

References are automatically graded using standardized criteria:

- **Grade A (Excellent)**: >500 chars, structured, language-matched, high vocabulary diversity
- **Grade B (Good)**: 200-500 chars, some structure, adequate content richness
- **Grade C (Satisfactory)**: 50-200 chars, minimal structure requirements
- **Grade F (Inadequate)**: <50 chars or unsuitable content

### Penalty System

The framework applies penalties for:
- **Strong Contradictions**: When NLI detects factual inconsistencies
- **Low Entailment**: When generated text doesn't follow from source material
- **Double Jeopardy Avoidance**: Prevents multiple penalties for the same issue

## Output Formats

### Main Results CSV (`results.csv`)
Comprehensive output with nested JSON fields containing detailed metrics, evidence, and analysis.

### Flat Results CSV (`results_flat.csv`)  
Flattened format with scalar values suitable for analysis tools:
- Basic metadata (timestamp, case_id, task, etc.)
- Final scores (final_cqi, raw_cqi, tier scores)
- Individual metrics (ROUGE, BLEU, BERTScore, etc.)
- NLI evidence (entailment/contradiction scores)
- Structural metrics (word counts, sections found)

### Tiers Results CSV (`results_tiers.csv`)
Long format for per-tier analysis:
```
run_id,case_id,task,tier,score,confidence
uuid123,CS4134184,email,semantic,0.8234,0.75
uuid123,CS4134184,email,pragmatic,0.7891,0.82
...
```

## Task Types

### Summary Evaluation
- **Optimal Length**: 50-200 words, 3-8 sentences
- **Key Metrics**: Semantic similarity, compression ratio, content coverage
- **Weights**: Pragmatic (40%), Semantic (35%), Structural (20%), Lexical (5%)

### Email Evaluation  
- **Format Requirements**: German greetings/closings, appropriate subject line
- **Length Range**: 80-400 words
- **Weights**: Semantic (30%), Pragmatic (30%), Structural (30%), Lexical (10%)
- **Special Features**: Formality scoring, greeting/closing detection

### Knowledge Base (KB) Evaluation
- **Required Sections**: Problem description, solution steps
- **Optional Sections**: Root cause analysis, prevention measures
- **Weights**: Pragmatic (45%), Semantic (30%), Structural (20%), Lexical (5%)
- **Structure Detection**: German section markers recognition

## Quality Assurance

### Confidence Quantification
Every metric includes confidence estimates based on:
- **Method Agreement**: Consistency across multiple evaluation approaches
- **Signal Strength**: Clarity and reliability of the evaluation signal
- **Reference Quality**: Impact of reference text quality on evaluation reliability

### Quality Warnings
The system generates warnings for:
- Low evaluation confidence (<0.5)
- Inadequate reference quality (Grade F)
- Missing semantic evaluation
- Potential evaluation reliability issues

### Confidence Levels
- **High Confidence** (>=0.8): Reliable evaluation, suitable for automated decisions
- **Medium Confidence** (0.6-0.8): Generally reliable, may benefit from review
- **Low Confidence** (<0.6): Uncertain evaluation, manual review recommended

## Performance Considerations

### GPU Acceleration
- **Automatic Detection**: System detects and utilizes CUDA-compatible GPUs
- **Model Loading**: Lazy loading of transformer models to optimize memory usage  
- **Batch Processing**: Efficient processing of multiple evaluations

### Memory Management
- **Chunked Processing**: Long texts are processed in manageable chunks
- **Model Caching**: Transformer models are cached between evaluations
- **Garbage Collection**: Automatic cleanup of large temporary objects


## Troubleshooting

### Common Issues

#### Import Errors
```
ImportError: No module named 'transformers'
```
**Solution**: Install requirements with `pip install -r requirements.txt`

#### CUDA Issues
```
GPU test failed: CUDA out of memory
```
**Solutions**:
- Reduce batch size in configuration
- Use CPU-only mode by setting `CUDA_VISIBLE_DEVICES=""`
- Close other GPU applications

#### NLTK Data Missing
```
LookupError: Resource punkt not found
```
**Solution**: The system automatically downloads NLTK data, but you can manually install:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

#### Configuration Errors
```
ValueError: Configuration file 'config.json' is required but not found
```
**Solution**: Ensure `config.json` exists and is properly formatted JSON

### Output Issues

#### Empty Results
- **Check case ID**: Verify case ID exists in CSV file
- **File permissions**: Ensure write permissions for output directory
- **Input validation**: Verify all required input files exist and are readable


