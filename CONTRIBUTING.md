# Contributing to ML Pipeline Studio

Thank you for your interest in contributing! This guide will help you get started.

## Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/<your-username>/ml-pipeline-studio.git
   cd ml-pipeline-studio
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the test suite:
   ```bash
   pytest tests/ -v
   ```

## How to Contribute

### Reporting Bugs

- Open an issue with a clear title and description
- Include steps to reproduce, expected behavior, and actual behavior
- Include Python version, OS, and relevant logs

### Suggesting Features

- Open an issue describing the feature and its use case
- Explain why it would be valuable to the project

### Submitting Changes

1. Create a new branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Make your changes
3. Add or update tests as needed
4. Ensure all tests pass:
   ```bash
   pytest tests/ -v
   ```
5. Commit with a clear message:
   ```bash
   git commit -m "Add: brief description of changes"
   ```
6. Push and open a pull request

## Code Guidelines

- Follow PEP 8 style conventions
- Use type hints where practical
- Keep functions focused and modular
- Use the existing logging system (`src/utils/logger.py`)
- Configuration belongs in YAML files, not hardcoded in source

## Commit Message Format

```
<type>: <short description>

<optional body>
```

Types: `Add`, `Fix`, `Update`, `Remove`, `Refactor`, `Docs`, `Test`

## Pull Request Process

1. Update documentation if your change affects usage
2. Add tests for new functionality
3. Ensure CI passes (all tests green)
4. PRs require one review before merging

## Project Areas Open for Contribution

- New model integrations (XGBoost, LightGBM, etc.)
- Additional data source loaders (Parquet, SQL, JSON)
- Enhanced feature engineering functions
- API authentication middleware
- Cloud deployment configurations
- Documentation improvements
