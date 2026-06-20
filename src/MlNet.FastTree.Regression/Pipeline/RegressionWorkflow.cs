using Microsoft.Extensions.Logging;
using Microsoft.ML;
using MlNet.FastTree.Regression.Data;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Evaluation;
using MlNet.FastTree.Regression.Models;
using MlNet.FastTree.Regression.Prediction;
using MlNet.FastTree.Regression.Training;

namespace MlNet.FastTree.Regression.Pipeline;

/// <summary>
/// Orchestrates the end-to-end machine-learning workflow:
/// load data -> split -> train -> evaluate -> predict sample rows.
///
/// This is the single entry point the host invokes, keeping <c>Program.cs</c>
/// thin and free of ML logic.
/// </summary>
public sealed class RegressionWorkflow
{
    private readonly MLContext _mlContext;
    private readonly IHousingDataSource _dataSource;
    private readonly IRegressionModelTrainer _trainer;
    private readonly IModelEvaluator _evaluator;
    private readonly IHousePricePredictor _predictor;
    private readonly TrainerOptions _options;
    private readonly ILogger<RegressionWorkflow> _logger;

    public RegressionWorkflow(
        MLContext mlContext,
        IHousingDataSource dataSource,
        IRegressionModelTrainer trainer,
        IModelEvaluator evaluator,
        IHousePricePredictor predictor,
        TrainerOptions options,
        ILogger<RegressionWorkflow> logger)
    {
        _mlContext = mlContext ?? throw new ArgumentNullException(nameof(mlContext));
        _dataSource = dataSource ?? throw new ArgumentNullException(nameof(dataSource));
        _trainer = trainer ?? throw new ArgumentNullException(nameof(trainer));
        _evaluator = evaluator ?? throw new ArgumentNullException(nameof(evaluator));
        _predictor = predictor ?? throw new ArgumentNullException(nameof(predictor));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    /// <summary>Runs the full pipeline and returns the evaluation metrics.</summary>
    public RegressionMetricsReport Run()
    {
        _logger.LogInformation("Loading data ({SampleSize} synthetic rows unless a CSV is configured).", _options.SampleSize);
        IDataView data = _dataSource.Load(_mlContext);

        DataOperationsCatalog.TrainTestData split =
            _mlContext.Data.TrainTestSplit(data, testFraction: _options.TestFraction, seed: _options.Seed);

        ITransformer model = _trainer.Train(split.TrainSet);

        RegressionMetricsReport report = _evaluator.Evaluate(model, split.TestSet);
        _logger.LogInformation("\n{Metrics}", report.ToReadableString());

        DemonstratePredictions(model);

        return report;
    }

    private void DemonstratePredictions(ITransformer model)
    {
        _logger.LogInformation("Sample predictions on hand-crafted observations:");

        foreach (HousingObservation example in SampleObservations())
        {
            HousePricePrediction prediction = _predictor.Predict(model, example);
            _logger.LogInformation(
                "  {Area} m^2, {Beds} bd, {Baths} ba, age {Age}, {Distance} km out, {Garage} garage => predicted {Price:F1}k",
                example.AreaSquareMeters, example.Bedrooms, example.Bathrooms,
                example.HouseAgeYears, example.DistanceToCityCenterKm, example.GarageSpaces,
                prediction.PredictedPrice);
        }
    }

    private static IEnumerable<HousingObservation> SampleObservations()
    {
        yield return new HousingObservation
        {
            AreaSquareMeters = 120, Bedrooms = 3, Bathrooms = 2,
            HouseAgeYears = 10, DistanceToCityCenterKm = 5, GarageSpaces = 1,
        };
        yield return new HousingObservation
        {
            AreaSquareMeters = 250, Bedrooms = 5, Bathrooms = 3,
            HouseAgeYears = 2, DistanceToCityCenterKm = 2, GarageSpaces = 2,
        };
        yield return new HousingObservation
        {
            AreaSquareMeters = 60, Bedrooms = 1, Bathrooms = 1,
            HouseAgeYears = 45, DistanceToCityCenterKm = 25, GarageSpaces = 0,
        };
    }
}
