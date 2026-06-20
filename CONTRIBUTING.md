# Contributing

Thanks for your interest! This is a portfolio / learning project, but
contributions and suggestions are welcome.

## Getting started

```bash
git clone <your-fork-url>
cd dotnet-mlnet-fasttree-regression
dotnet build
dotnet test
```

## Guidelines

- Keep `Program.cs` thin; put logic in the appropriate layer
  (`Data`, `Training`, `Evaluation`, `Prediction`, `Pipeline`).
- Follow the existing SOLID structure: depend on interfaces, not concretions.
- Avoid magic strings; reuse `SchemaColumns`.
- Add or update unit tests for any behavioural change (`dotnet test` must pass).
- Run `dotnet format` before submitting.
- **Never commit secrets, real datasets, or trained model binaries.**

## Pull requests

1. Create a feature branch.
2. Make focused commits with clear messages.
3. Ensure `dotnet build` and `dotnet test` succeed.
4. Open a PR describing the change and its motivation.
