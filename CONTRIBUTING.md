# Contributing to Portfolio Optimization

Terima kasih atas minat Anda untuk berkontribusi pada project Portfolio Optimization! 

## Cara Berkontribusi

### 1. Setup Development Environment

```bash
# Clone repository
git clone https://github.com/yourusername/portofolio-optimization.git
cd portofolio-optimization

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows
.venv\Scripts\activate
# Unix/MacOS
source .venv/bin/activate

# Install in development mode
pip install -e ".[dev]"
```

### 2. Development Workflow

1. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**
   - Write code following the existing style
   - Add tests for new functionality
   - Update documentation if needed

3. **Run tests**
   ```bash
   make test
   ```

4. **Check code quality**
   ```bash
   make lint
   make format
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: description of your changes"
   ```

6. **Push and create Pull Request**
   ```bash
   git push origin feature/your-feature-name
   ```

### 3. Code Style

- Follow PEP 8 style guide
- Use type hints for function parameters and return values
- Write docstrings for all public functions and classes
- Keep functions small and focused
- Use meaningful variable and function names

### 4. Testing

- Write tests for all new functionality
- Ensure all existing tests pass
- Aim for high test coverage
- Use descriptive test names

### 5. Documentation

- Update README.md if adding new features
- Add docstrings to new functions and classes
- Update examples if API changes

### 6. Commit Messages

Use conventional commit format:
- `Add:` for new features
- `Fix:` for bug fixes
- `Update:` for improvements
- `Remove:` for removing features
- `Docs:` for documentation changes

### 7. Pull Request Guidelines

- Provide a clear description of changes
- Include tests for new functionality
- Ensure all tests pass
- Update documentation if needed
- Reference any related issues

## Getting Help

If you have questions or need help:
- Open an issue on GitHub
- Check existing issues and discussions
- Review the documentation

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help others learn and grow
- Follow the project's coding standards

Thank you for contributing! 🚀 