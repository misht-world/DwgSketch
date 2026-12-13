using System;
using System.Collections.Generic;

namespace DwgSketch.Core;

/// <summary>Подрезка полилиний по произвольному (в т.ч. вогнутому) полигону клипа.</summary>
public static class PolylineClipper
{
    public static List<List<Point2>> Clip(IReadOnlyList<Point2> line, IReadOnlyList<Point2> polygon)
    {
        var result = new List<List<Point2>>();
        if (line.Count < 2 || polygon.Count < 3)
        {
            return result;
        }

        List<Point2>? current = null;
        for (int i = 0; i + 1 < line.Count; i++)
        {
            Point2 a = line[i], b = line[i + 1];
            var ts = new List<double> { 0, 1 };
            for (int j = 0; j < polygon.Count; j++)
            {
                double? t = SegmentParam(a, b, polygon[j], polygon[(j + 1) % polygon.Count]);
                if (t.HasValue)
                {
                    ts.Add(t.Value);
                }
            }

            ts.Sort();
            for (int k = 0; k + 1 < ts.Count; k++)
            {
                double t0 = ts[k], t1 = ts[k + 1];
                if (t1 - t0 < 1e-12)
                {
                    continue;
                }

                Point2 p0 = Lerp(a, b, t0), p1 = Lerp(a, b, t1);
                bool inside = Contains(polygon, Lerp(a, b, (t0 + t1) / 2));
                if (inside)
                {
                    if (current == null)
                    {
                        current = new List<Point2> { p0 };
                    }
                    else if (Dist(current[current.Count - 1], p0) > 1e-9)
                    {
                        current.Add(p0);
                    }

                    current.Add(p1);
                }
                else if (current != null)
                {
                    Flush(result, ref current);
                }
            }
        }

        Flush(result, ref current);
        return result;
    }

    private static void Flush(List<List<Point2>> result, ref List<Point2>? current)
    {
        if (current is { Count: >= 2 })
        {
            result.Add(current);
        }

        current = null;
    }

    private static Point2 Lerp(Point2 a, Point2 b, double t) => new(a.X + (b.X - a.X) * t, a.Y + (b.Y - a.Y) * t);

    private static double Dist(Point2 a, Point2 b) => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));

    /// <summary>Параметр t на отрезке a–b пересечения с отрезком c–d (если есть).</summary>
    private static double? SegmentParam(Point2 a, Point2 b, Point2 c, Point2 d)
    {
        double rx = b.X - a.X, ry = b.Y - a.Y, sx = d.X - c.X, sy = d.Y - c.Y;
        double den = rx * sy - ry * sx;
        if (Math.Abs(den) < 1e-15)
        {
            return null;
        }

        double t = ((c.X - a.X) * sy - (c.Y - a.Y) * sx) / den;
        double u = ((c.X - a.X) * ry - (c.Y - a.Y) * rx) / den;
        return t > 0 && t < 1 && u >= 0 && u <= 1 ? t : null;
    }

    /// <summary>Точка внутри полигона (чётно-нечётное правило).</summary>
    public static bool Contains(IReadOnlyList<Point2> poly, Point2 p)
    {
        bool inside = false;
        for (int i = 0, j = poly.Count - 1; i < poly.Count; j = i++)
        {
            if ((poly[i].Y > p.Y) != (poly[j].Y > p.Y) &&
                p.X < (poly[j].X - poly[i].X) * (p.Y - poly[i].Y) / (poly[j].Y - poly[i].Y) + poly[i].X)
            {
                inside = !inside;
            }
        }

        return inside;
    }
}
