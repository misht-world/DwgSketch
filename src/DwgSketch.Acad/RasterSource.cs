using System;
using System.IO;
using Autodesk.AutoCAD.DatabaseServices;
using Autodesk.AutoCAD.Geometry;
using DwgSketch.Core;

namespace DwgSketch.Acad;

/// <summary>Исходный растр: оригинальный файл, размер в пикселях, ориентация и клип.</summary>
public sealed class RasterSource
{
    public string FilePath { get; init; } = string.Empty;
    public RasterTransform Transform { get; init; } = null!;
    /// <summary>Клип в пикселях движка (null — без клипа).</summary>
    public Point2[]? ClipPx { get; init; }
    public string Name { get; init; } = string.Empty;

    public static RasterSource Read(Transaction tr, RasterImage image, Database db)
    {
        var def = (RasterImageDef)tr.GetObject(image.ImageDefId, OpenMode.ForRead);
        string path = Resolve(def, db);

        Vector2d size = def.Size;
        int w = (int)Math.Round(size.X), h = (int)Math.Round(size.Y);
        CoordinateSystem3d cs = image.Orientation;
        // Xaxis/Yaxis — векторы на всю ширину/высоту растра (проверить в AutoCAD, manual-tests)
        var t = new RasterTransform(
            new Point3(cs.Origin.X, cs.Origin.Y, cs.Origin.Z),
            new Point3(cs.Xaxis.X, cs.Xaxis.Y, cs.Xaxis.Z),
            new Point3(cs.Yaxis.X, cs.Yaxis.Y, cs.Yaxis.Z),
            w, h);

        Point2[]? clip = null;
        if (image.IsClipped)
        {
            Point2dCollection b = image.GetClipBoundary();
            clip = new Point2[b.Count];
            for (int i = 0; i < b.Count; i++)
            {
                clip[i] = t.ClipPointToEngine(b[i].X, b[i].Y);
            }

            // Прямоугольный клип из двух точек (углы) — разворачиваем в четыре
            if (clip.Length == 2)
            {
                Point2 a = clip[0], c = clip[1];
                clip = new[] { a, new Point2(c.X, a.Y), c, new Point2(a.X, c.Y) };
            }
        }

        return new RasterSource { FilePath = path, Transform = t, ClipPx = clip, Name = Path.GetFileNameWithoutExtension(path) };
    }

    private static string Resolve(RasterImageDef def, Database db)
    {
        foreach (string candidate in new[] { def.ActiveFileName, def.SourceFileName })
        {
            if (string.IsNullOrWhiteSpace(candidate))
            {
                continue;
            }

            if (File.Exists(candidate))
            {
                return candidate;
            }

            // Относительный путь — от папки DWG, затем по путям поиска AutoCAD (Support/Project)
            string? dwgDir = Path.GetDirectoryName(db.Filename);
            if (!string.IsNullOrEmpty(dwgDir) && File.Exists(Path.Combine(dwgDir, candidate)))
            {
                return Path.Combine(dwgDir, candidate);
            }

            try
            {
                return Autodesk.AutoCAD.DatabaseServices.HostApplicationServices.Current.FindFile(
                    Path.GetFileName(candidate), db, FindFileHint.Default);
            }
            catch (Autodesk.AutoCAD.Runtime.Exception)
            {
                // следующий кандидат
            }
        }

        throw new FileNotFoundException(
            $"Файл растра не найден: {(string.IsNullOrWhiteSpace(def.ActiveFileName) ? def.SourceFileName : def.ActiveFileName)}");
    }
}
