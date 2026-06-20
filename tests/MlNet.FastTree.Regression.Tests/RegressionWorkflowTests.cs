using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Data;
using MlNet.FastTree.Regression.Evaluation;
using MlNet.FastTree.Regression.Models;
using MlNet.FastTree.Regression.Training;

namespace MlNet.FastTree.Regression.Tests;

public class RegressionWorkflowTests
{
    [Fact]
    public void TrainAndEvaluate_LearnsSignalFromSyntheticData()
    {
        var options = new TrainerOptions { SampleSize = 1_500, Seed = 42, NumberOfTrees = 100 };
        var mlContext = new MLContext(seed: options.Seed);

        IDataView data = new SyntheticHousingDataSource(options).Load(mlContext);
        var split = mlContext.Data.TrainTestSplit(data, testFraction: options.TestFraction, seed: options.Seed);

        var trainer = new FastTreeRegressionModelTrainer(
            mlContext, options, NullLogger<FastTreeRegressionModelTrainer>.Instance);
        ITransformer model = trainer.Train(split.TrainSet);

        var evaluator = new RegressionModelEvaluator(mlContext, NullLogger<RegressionModelEvaluator>.Instance);
        RegressionMetricsReport report = evaluator.Evaluate(model, split.TestSet);

        // The synthetic relationship is strong, so a healthy model should explain
        // most of the variance. This guards against a broken pipeline.
        Assert.True(report.RSquared > 0.8,
            $"Expected R^2 > 0.8 on learnable synthetic data but got {report.RSquared:F3}.");
        Assert.True(report.RootMeanSquaredError > 0);
    }
}
