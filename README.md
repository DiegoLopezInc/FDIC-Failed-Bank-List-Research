# FDIC-Failed-Bank-List-Research

## Overview
This project analyzes the FDIC Failed Bank List to investigate potential correlations between bank failures and economic indicators.

## 🚀 NEW: Quantitative Finance ReAG Agent System

**A comprehensive quantitative finance research system has been added to this repository!**

### Features:
- 📊 **Drawdown Analysis**: Mathematical formulas from `Drawdown_formulas.pdf`
- 💼 **Portfolio Management**: $10,000 portfolio simulator with risk controls
- 📈 **FRED API Integration**: Access 100+ economic indicators
- 🤖 **ReAG Graph Agent**: AI-powered quantitative research assistant
- 🧠 **LLM Integration**: Gemini 3 Pro + HuggingFace models
- ✅ **Evaluation System**: Tinker API integration for performance tracking

**[📖 View Full Documentation](QUANT_FINANCE_README.md)**

### Quick Start:
```bash
# Install dependencies
pip install -r requirements.txt

# Set up API keys
cp .env.example .env
# Edit .env with your API keys

# Run complete demo
cd examples && python complete_demo.py

# Run tests
pytest quant_finance/tests/
```

---

## Original FDIC Analysis App

## Setup and Installation
1. Clone this repository
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```
   streamlit run app.py
   ```

## Data Source
The data is sourced from the FDIC Failed Bank List, available at: https://catalog.data.gov/dataset/fdic-failed-bank-list

## Project Structure
- `app.py`: Main Streamlit application
- `dataCleaner.py`: Data cleaning and processing functions
- `dataGetter.py`: Script to download the latest data
- `bank_failures.csv`: Raw data file
- **`quant_finance/`**: Quantitative finance research system (NEW!)
  - `core/`: Drawdown & portfolio management
  - `agents/`: ReAG graph agents
  - `data/`: FRED API & data pipelines
  - `models/`: LLM integration
  - `evaluation/`: Tinker evaluation system
  - `tests/`: Comprehensive test suite
- `examples/`: Example scripts and demos
- `Drawdown_formulas.pdf`: Mathematical foundation for drawdown analysis

## Future Work
- Implement hypothesis testing to validate the correlation between bank failures and economic indicators
- Add more advanced visualizations and analysis
- Integrate real-time data updates

## Contributors
Diego Lopez

## License
[Still need to choose an appropriate license for this project]