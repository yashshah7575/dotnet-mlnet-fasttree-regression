using Microsoft.ML;

namespace MlNet.FastTree.Regression.Data;

/// <summary>
/// Abstraction over the origin of the training data. Implementations can
/// generate synthetic data or read a real CSV file without the rest of the
/// pipeline knowing the difference (Dependency Inversion Principle).
/// </summary>
public interface IHousingDataSource
{
    /// <summary>
    /// Returns the data as an ML.NET <see cref="IDataView"/> ready for training.
    /// </summary>
    IDataView Load(MLContext mlContext);
}
