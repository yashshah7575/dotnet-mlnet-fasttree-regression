using Microsoft.Extensions.Logging;
using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Training;

/// <summary>
/// Trains a gradient-boosted decision tree regressor (FastTree).
///
/// The pipeline:
///   1. Concatenate the numeric feature columns into a single "Features" vector.
///   2. Normalise the features to a comparable scale.
///   3. Fit a FastTree regression trainer using the configured hyper-parameters.
/// </summary>
public sealed class FastTreeRegressionModelTrainer : IRegressionModelTrainer
{
    private readonly MLContext _mlContext;
    private readonly TrainerOptions _options;
    private readonly ILogger<FastTreeRegressionModelTrainer> _logger;

    public FastTreeRegressionModelTrainer(
        MLContext mlContext,
        TrainerOptions options,
        ILogger<FastTreeRegressionModelTrainer> logger)
    {
        _mlContext = mlContext ?? throw new ArgumentNullException(nameof(mlContext));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public ITransformer Train(IDataView trainingData)
    {
        ArgumentNullException.ThrowIfNull(trainingData);

        _logger.LogInformation(
            "Training FastTree regressor (trees={Trees}, leaves={Leaves}, learningRate={LearningRate}).",
            _options.NumberOfTrees, _options.NumberOfLeaves, _options.LearningRate);

        var trainerOptions = new FastTreeRegressionTrainer.Options
        {
            LabelColumnName = SchemaColumns.Label,
            FeatureColumnName = SchemaColumns.Features,
            NumberOfLeaves = _options.NumberOfLeaves,
            NumberOfTrees = _options.NumberOfTrees,
            MinimumExampleCountPerLeaf = _options.MinimumExampleCountPerLeaf,
            LearningRate = _options.LearningRate,
        };

        var pipeline = _mlContext.Transforms
            .Concatenate(SchemaColumns.Features, SchemaColumns.FeatureColumnNames)
            .Append(_mlContext.Transforms.NormalizeMinMax(SchemaColumns.Features))
            .Append(_mlContext.Regression.Trainers.FastTree(trainerOptions));

        ITransformer model = pipeline.Fit(trainingData);

        _logger.LogInformation("Model training complete.");
        return model;
    }
}
