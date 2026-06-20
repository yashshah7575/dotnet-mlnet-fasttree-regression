using Microsoft.ML;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Prediction;

/// <summary>
/// Produces price predictions for individual housing observations using a
/// trained model.
/// </summary>
public interface IHousePricePredictor
{
    /// <summary>Predicts the price for a single observation.</summary>
    HousePricePrediction Predict(ITransformer model, HousingObservation observation);
}
