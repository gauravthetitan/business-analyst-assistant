# Business Analyst Assistant CLI

A command-line tool that provides automated data profiling, trend detection, anomaly flagging, and natural language Q&A — all powered by a local LLM via Ollama.

## 🚀 Features

1. **--profile**: Load CSV, show shape, column types, and comprehensive statistics
2. **--trends**: Detect numeric columns going up/down/flat over time
3. **--anomalies**: Flag statistical outliers using IQR method
4. **--ask**: Ask plain English questions about your data
5. **--report**: Generate full analysis report saved as report.txt

## 📋 Prerequisites

- Python 3.10+
- Ollama installed and running
- A compatible LLM model (e.g., gemma4:latest)

## 🛠️ Installation

1. **Clone or download this repository**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure Ollama is running with the correct model**
   ```bash
   # Check if Ollama is running
   ollama list
   
   # Pull the model if needed (adjust model name as needed)
   ollama pull gemma4:latest
   ```

5. **Configure .env file**
   - The `.env` file is already configured with defaults
   - Adjust `OLLAMA_MODEL` if you're using a different model
   - Adjust `OLLAMA_HOST` if Ollama is running on a different host/port

## 📖 Usage

### Basic Commands

```bash
# Show help
python main.py --help

# Profile the default CSV (sample_data.csv)
python main.py --profile

# Detect trends
python main.py --trends

# Find anomalies
python main.py --anomalies

# Ask a question
python main.py --ask "What is the total profit?"

# Generate full report
python main.py --report
```

### Using a Custom CSV File

```bash
# Specify a different CSV file
python main.py --file your_data.csv --profile
python main.py --file your_data.csv --trends
python main.py --file your_data.csv --ask "What are the top regions?"
```

## 📊 Sample Data

The project includes `sample_data.csv` with realistic synthetic sales data:
- **28 days** of sales data (4 weeks)
- **4 regions**: North, South, East, West
- **4 products**: Widget A, Widget B, Gadget X, Gadget Y
- **Columns**: date, region, product, sales, units, profit
- **3 intentional anomalies** for testing outlier detection

To regenerate the sample data:
```bash
python generate_sample.py
```

## 🏗️ Architecture

The project follows strict separation of concerns:

```
main.py          → CLI entry point, argument parsing, orchestration
├── analyst.py   → Pure pandas/numpy analysis (NO LLM calls)
├── llm.py       → All Ollama LLM interactions (receives summaries only)
└── report.py    → Assembly layer, rich terminal output, file writing
```

**Key Design Principles:**
- `analyst.py` never imports `llm.py`
- `llm.py` never imports `analyst.py`
- LLM only receives precomputed text summaries, never raw CSV data
- All functions have docstrings and type hints
- Graceful error handling with custom exceptions

## 🎨 Output

The tool provides:
- **Beautiful terminal output** using Rich library (tables, panels, colors, spinners)
- **LLM interpretations** in plain English for business stakeholders
- **Text reports** saved to disk with both narrative and raw statistics

## 🔧 Configuration (.env)

```env
# Path to default CSV file
DEFAULT_CSV_PATH=sample_data.csv

# Ollama model name
OLLAMA_MODEL=gemma4:latest

# Ollama API endpoint
OLLAMA_HOST=http://localhost:11434

# Report output filename
REPORT_FILENAME=report.txt
```

## 🧪 Testing

Test each flag individually:

```bash
# Test profile
python main.py --profile

# Test trends
python main.py --trends

# Test anomalies
python main.py --anomalies

# Test Q&A
python main.py --ask "What is the average sales per region?"

# Test report generation
python main.py --report
```

## 🐛 Troubleshooting

### "Ollama is not available"
- Ensure Ollama is installed and running: `ollama list`
- Check if the model is pulled: `ollama pull gemma4:latest`
- Verify OLLAMA_HOST in .env matches your Ollama server

### "CSV file not found"
- Check the file path is correct
- Ensure the file exists in the specified location
- Use absolute paths if relative paths don't work

### Import errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Activate your virtual environment if using one

## 📝 Code Standards

- Every function has a docstring
- Type hints on all function signatures
- Separate concerns strictly (analyst/llm/report layers)
- All LLM prompts use role prompting + chain-of-thought
- Rich library for all terminal output
- Graceful exception handling with user-friendly messages

## 📦 Project Structure

```
business-analyst/
├── main.py              # CLI entry point
├── analyst.py           # Data profiling, trends, anomalies
├── llm.py               # LLM integration via Ollama
├── report.py            # Report generation and terminal output
├── generate_sample.py   # Sample data generator
├── .env                 # Configuration (not committed)
├── .gitignore           # Git ignore rules
├── requirements.txt     # Python dependencies
├── sample_data.csv      # Sample sales data
└── README.md            # This file
```

## 🎯 Example Workflow

1. **Start with profiling** to understand your data:
   ```bash
   python main.py --profile
   ```

2. **Check for trends** in time-series data:
   ```bash
   python main.py --trends
   ```

3. **Find outliers** that need investigation:
   ```bash
   python main.py --anomalies
   ```

4. **Ask specific questions** about your data:
   ```bash
   python main.py --ask "Which product has the highest profit margin?"
   ```

5. **Generate a full report** for stakeholders:
   ```bash
   python main.py --report
   ```

## 📄 License

This project is provided as-is for educational and commercial use.

## 🤝 Contributing

Feel free to extend this tool with additional analysis features, visualizations, or LLM capabilities!

---

**Built with:** Python, pandas, numpy, Ollama, Rich
