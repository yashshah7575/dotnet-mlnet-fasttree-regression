using Microsoft.ML;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Prediction;

/// <summary>
/// Wraps an ML.NET <see cref="PredictionEngine{TSrc,TDst}"/> to score single
/// observations. Note: <c>PredictionEngine</c> is not thread-safe; for a web
/// service use <c>PredictionEnginePool</c> instead.
/// </summary>
public sealed class HousePricePredictor : IHousePricePredictor
{
    private readonly MLContext _mlContext;

    public HousePricePredictor(MLContext mlContext)
    {
        _mlContext = mlContext ?? throw new ArgumentNullException(nameof(mlContext));
    }

    public HousePricePrediction Predict(ITransformer model, HousingObservation observation)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(observation);

        PredictionEngine<HousingObservation, HousePricePrediction> engine =
            _mlContext.Model.CreatePredictionEngine<HousingObservation, HousePricePrediction>(model);

        return engine.Predict(observation);
    }
}
