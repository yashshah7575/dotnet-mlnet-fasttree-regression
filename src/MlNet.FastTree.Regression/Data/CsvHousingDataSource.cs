using Microsoft.ML;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Data;

/// <summary>
/// Loads housing data from a delimited text file. Use this to swap the
/// synthetic sample data for your own dataset without touching the pipeline.
/// The file must match the column order of <see cref="HousingObservation"/>.
/// </summary>
public sealed class CsvHousingDataSource : IHousingDataSource
{
    private readonly TrainerOptions _options;

    public CsvHousingDataSource(TrainerOptions options)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));

        if (string.IsNullOrWhiteSpace(_options.DataPath))
        {
            throw new ArgumentException("DataPath must be provided to load CSV data.", nameof(options));
        }
    }

    public IDataView Load(MLContext mlContext)
    {
        if (!File.Exists(_options.DataPath))
        {
            throw new FileNotFoundException(
                $"Training data file not found at '{_options.DataPath}'.", _options.DataPath);
        }

        return mlContext.Data.LoadFromTextFile<HousingObservation>(
            path: _options.DataPath!,
            separatorChar: _options.SeparatorChar,
            hasHeader: _options.HasHeader);
    }
}
