using Microsoft.Extensions.Logging;
using Microsoft.ML;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Evaluation;

/// <summary>
/// Scores the test set with the trained model and computes standard regression
/// metrics (R^2, MAE, RMSE). Evaluating on held-out data gives an honest,
/// out-of-sample estimate of model quality.
/// </summary>
public sealed class RegressionModelEvaluator : IModelEvaluator
{
    private readonly MLContext _mlContext;
    private readonly ILogger<RegressionModelEvaluator> _logger;

    public RegressionModelEvaluator(MLContext mlContext, ILogger<RegressionModelEvaluator> logger)
    {
        _mlContext = mlContext ?? throw new ArgumentNullException(nameof(mlContext));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public RegressionMetricsReport Evaluate(ITransformer model, IDataView testData)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(testData);

        _logger.LogInformation("Evaluating model on the held-out test set.");

        IDataView scored = model.Transform(testData);
        var metrics = _mlContext.Regression.Evaluate(scored, labelColumnName: SchemaColumns.Label);

        return new RegressionMetricsReport(
            RSquared: metrics.RSquared,
            MeanAbsoluteError: metrics.MeanAbsoluteError,
            RootMeanSquaredError: metrics.RootMeanSquaredError,
            LossFunction: metrics.LossFunction);
    }
}
