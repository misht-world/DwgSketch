namespace DwgSketch.Core;

/// <summary>Точка на плоскости (пиксели или чертёж).</summary>
public readonly record struct Point2(double X, double Y);

/// <summary>Трёхмерный вектор/точка WCS.</summary>
public readonly record struct Point3(double X, double Y, double Z);
