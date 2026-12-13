using System;

namespace DwgSketch.Core;

/// <summary>
/// Преобразование «пиксель оригинала → WCS» по ориентации растра AutoCAD (SPEC §4.2).
/// Origin — нижний левый угол, U и V — векторы вдоль всей ширины и всей высоты растра.
/// </summary>
public sealed class RasterTransform
{
    public RasterTransform(Point3 origin, Point3 u, Point3 v, int widthPx, int heightPx)
    {
        if (widthPx <= 0 || heightPx <= 0)
        {
            throw new ArgumentException("Размер растра в пикселях должен быть положительным.");
        }

        Origin = origin;
        U = u;
        V = v;
        WidthPx = widthPx;
        HeightPx = heightPx;
    }

    public Point3 Origin { get; }
    public Point3 U { get; }
    public Point3 V { get; }
    public int WidthPx { get; }
    public int HeightPx { get; }

    /// <summary>Лежит ли растр в плоскости, параллельной XY (поддерживается в v1).</summary>
    public bool IsPlanarXY => Math.Abs(U.Z) < 1e-9 && Math.Abs(V.Z) < 1e-9;

    /// <summary>P = Origin + U·(x/W) + V·((H − y)/H). Точка (0,0) движка — левый верхний угол.</summary>
    public Point3 ToWcs(double x, double y)
    {
        double a = x / WidthPx;
        double b = (HeightPx - y) / HeightPx;
        return new Point3(
            Origin.X + U.X * a + V.X * b,
            Origin.Y + U.Y * a + V.Y * b,
            Origin.Z + U.Z * a + V.Z * b);
    }

    /// <summary>Точка WCS относительно начала растра (для геометрии внутри блока).</summary>
    public Point2 ToLocalXY(double x, double y)
    {
        Point3 p = ToWcs(x, y);
        return new Point2(p.X - Origin.X, p.Y - Origin.Y);
    }

    /// <summary>
    /// Граница клипа AutoCAD → пиксели движка. AutoCAD отдаёт клип в пикселях с началом в левом нижнем углу,
    /// центр левого нижнего пикселя — (0,0), т.е. угол растра — (−0.5, −0.5) (проверить в AutoCAD, manual-tests).
    /// </summary>
    public Point2 ClipPointToEngine(double cx, double cy) => new(cx + 0.5, HeightPx - (cy + 0.5));
}
