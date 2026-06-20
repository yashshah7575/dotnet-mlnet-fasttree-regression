using MlNet.FastTree.Regression.Data;
using MlNet.FastTree.Regression.Models;

namespace MlNet.FastTree.Regression.Tests;

public class SyntheticHousingDataSourceTests
{
    [Fact]
    public void Generate_ProducesRequestedNumberOfRows()
    {
        IReadOnlyList<HousingObservation> rows = SyntheticHousingDataSource.Generate(500, seed: 1);

        Assert.Equal(500, rows.Count);
    }

    [Fact]
    public void Generate_IsDeterministicForSameSeed()
    {
        var first = SyntheticHousingDataSource.Generate(50, seed: 7);
        var second = SyntheticHousingDataSource.Generate(50, seed: 7);

        for (var i = 0; i < first.Count; i++)
        {
            Assert.Equal(first[i].Price, second[i].Price, precision: 4);
            Assert.Equal(first[i].AreaSquareMeters, second[i].AreaSquareMeters, precision: 4);
        }
    }

    [Fact]
    public void Generate_ProducesPositivePrices()
    {
        var rows = SyntheticHousingDataSource.Generate(1_000, seed: 3);

        Assert.All(rows, row => Assert.True(row.Price > 0, "Price should always be positive."));
    }

    [Fact]
    public void Generate_ThrowsForNonPositiveCount()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SyntheticHousingDataSource.Generate(0, seed: 1));
    }

    [Fact]
    public void BasePriceFormula_IncreasesWithArea()
    {
        float small = SyntheticHousingDataSource.BasePriceFormula(80, 3, 2, 10, 5, 1);
        float large = SyntheticHousingDataSource.BasePriceFormula(200, 3, 2, 10, 5, 1);

        Assert.True(large > small, "Larger area should yield a higher base price.");
    }

    [Fact]
    public void BasePriceFormula_DecreasesWithAge()
    {
        float newHouse = SyntheticHousingDataSource.BasePriceFormula(120, 3, 2, 1, 5, 1);
        float oldHouse = SyntheticHousingDataSource.BasePriceFormula(120, 3, 2, 60, 5, 1);

        Assert.True(newHouse > oldHouse, "An older house should be priced lower, all else equal.");
    }
}
