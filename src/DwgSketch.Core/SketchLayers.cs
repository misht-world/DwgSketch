using System;
using System.Collections.Generic;

namespace DwgSketch.Core;

/// <summary>Слой DWG для слоя результата: имя, цвет и вес линии (в сотых долях мм).</summary>
public sealed record LayerStyle(string Name, short Color, int LineWeight);

/// <summary>Таблица слоёв SPEC §6. Контуры — толстые, тон — тонкий (по просьбе пользователя); веса стартовые.</summary>
public static class SketchLayers
{
    public const short Color = 7;

    // Допустимые веса AutoCAD: 0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100, ...
    private static readonly Dictionary<string, int> Weights = new()
    {
        ["contour"] = 50,
        ["detail"] = 25,
        ["veg"] = 9,
    };

    private static readonly int[] HatchWeights = { 5, 9, 9, 13, 13, 13 };

    public static LayerStyle For(string id)
    {
        string name = "SKETCH_" + id.ToUpperInvariant();
        if (Weights.TryGetValue(id, out int w))
        {
            return new LayerStyle(name, Color, w);
        }

        if (id.StartsWith("hatch_", StringComparison.Ordinal) && int.TryParse(id.Substring(6), out int n) && n >= 1)
        {
            return new LayerStyle(name, Color, HatchWeights[Math.Min(n, HatchWeights.Length) - 1]);
        }

        return new LayerStyle(name, Color, 9);
    }
}

/// <summary>Ограничение объёма (SPEC §3.2): предупреждение, если результат слишком тяжёл для DWG.</summary>
public static class SketchLimits
{
    public const int WarnVertices = 300_000;
    public const int MaxVertices = 1_000_000;

    public static string? Check(SketchResult result)
    {
        if (result.VertexCount > MaxVertices)
        {
            return $"Слишком много вершин: {result.VertexCount:N0} (предел {MaxVertices:N0}). Выберите плотность «light» или стиль «Скетч».";
        }

        return result.VertexCount > WarnVertices
            ? $"Тяжёлый результат: {result.VertexCount:N0} вершин, DWG может стать медленным."
            : null;
    }
}
