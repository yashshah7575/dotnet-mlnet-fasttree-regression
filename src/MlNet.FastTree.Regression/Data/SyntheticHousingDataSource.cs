using Microsoft.ML;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Data;

/// <summary>
/// Generates a deterministic, fully synthetic housing dataset.
///
/// The price is derived from a known linear formula plus controlled noise so
/// the relationship is learnable and the example is reproducible. No real,
/// proprietary or scraped data is used anywhere in this project.
/// </summary>
public sealed class SyntheticHousingDataSource : IHousingDataSource
{
    private readonly TrainerOptions _options;

    public SyntheticHousingDataSource(TrainerOptions options)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
    }

    public IDataView Load(MLContext mlContext)
    {
        IEnumerable<HousingObservation> rows = Generate(_options.SampleSize, _options.Seed);
        return mlContext.Data.LoadFromEnumerable(rows);
    }

    /// <summary>
    /// Produces <paramref name="count"/> synthetic rows using a fixed
    /// <paramref name="seed"/>. Exposed publicly so unit tests can assert on
    /// the generated data directly.
    /// </summary>
    public static IReadOnlyList<HousingObservation> Generate(int count, int seed)
    {
        if (count <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count), "Sample size must be positive.");
        }

        var random = new Random(seed);
        var observations = new List<HousingObservation>(count);

        for (var i = 0; i < count; i++)
        {
            float area = Lerp(45f, 320f, random.NextDouble());
            float bedrooms = random.Next(1, 7);
            float bathrooms = random.Next(1, 5);
            float age = random.Next(0, 80);
            float distance = Lerp(0.5f, 35f, random.NextDouble());
            float garage = random.Next(0, 4);

            float price = BasePriceFormula(area, bedrooms, bathrooms, age, distance, garage);

            // Add proportional Gaussian noise so the model cannot perfectly fit.
            float noise = (float)(NextGaussian(random) * price * 0.05);
            price = MathF.Max(20f, price + noise);

            observations.Add(new HousingObservation
            {
                AreaSquareMeters = Round(area),
                Bedrooms = bedrooms,
                Bathrooms = bathrooms,
                HouseAgeYears = age,
                DistanceToCityCenterKm = Round(distance),
                GarageSpaces = garage,
                Price = Round(price),
            });
        }

        return observations;
    }

    /// <summary>
    /// The ground-truth pricing relationship (in thousands of currency units).
    /// Kept in one place so tests and the generator agree.
    /// </summary>
    public static float BasePriceFormula(
        float area,
        float bedrooms,
        float bathrooms,
        float age,
        float distance,
        float garage)
    {
        return 30f
            + (area * 1.8f)
            + (bedrooms * 12f)
            + (bathrooms * 9f)
            - (age * 1.1f)
            - (distance * 2.5f)
            + (garage * 7f);
    }

    private static float Lerp(float min, float max, double t) => (float)(min + ((max - min) * t));

    private static float Round(float value) => MathF.Round(value, 2);

    // Box-Muller transform for a standard normal sample.
    private static double NextGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }
}
