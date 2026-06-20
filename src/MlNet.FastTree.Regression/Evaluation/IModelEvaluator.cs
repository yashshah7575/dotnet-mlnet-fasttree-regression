using Microsoft.ML;

namespace MlNet.FastTree.Regression.Evaluation;

/// <summary>
/// Evaluates a trained model against a held-out test set.
/// </summary>
public interface IModelEvaluator
{
    RegressionMetricsReport Evaluate(ITransformer model, IDataView testData);
}
