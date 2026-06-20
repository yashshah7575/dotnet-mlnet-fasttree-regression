using Microsoft.ML;

namespace MlNet.FastTree.Regression.Training;

/// <summary>
/// Builds and fits a regression model from a training <see cref="IDataView"/>.
/// </summary>
public interface IRegressionModelTrainer
{
    /// <summary>
    /// Trains the model and returns the fitted transformer (the full pipeline).
    /// </summary>
    ITransformer Train(IDataView trainingData);
}
