using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Autodesk.AutoCAD.DatabaseServices;
using Autodesk.AutoCAD.Geometry;
using DwgSketch.Core;

namespace DwgSketch.Acad;

/// <summary>Запись результата в DWG: один блок со слоями, ссылка в точке растра (SPEC §6).</summary>
public static class DrawingWriter
{
    private const string AppName = "DWGSKETCH";

    /// <summary>Блоки предыдущих запусков для этого растра (по XData с хэндлом растра).</summary>
    public static List<ObjectId> FindPrevious(Transaction tr, RasterImage raster)
    {
        var owner = (BlockTableRecord)tr.GetObject(raster.BlockId, OpenMode.ForRead);
        string handle = raster.Handle.ToString();
        var res = new List<ObjectId>();
        foreach (ObjectId id in owner)
        {
            if (tr.GetObject(id, OpenMode.ForRead) is BlockReference br && ReadMark(br) == handle)
            {
                res.Add(id);
            }
        }

        return res;
    }

    public static void RemovePrevious(Transaction tr, IEnumerable<ObjectId> refs)
    {
        foreach (ObjectId id in refs)
        {
            var br = (BlockReference)tr.GetObject(id, OpenMode.ForWrite);
            ObjectId def = br.BlockTableRecord;
            br.Erase();
            var btr = (BlockTableRecord)tr.GetObject(def, OpenMode.ForWrite);
            if (!btr.GetBlockReferenceIds(true, false).Cast<ObjectId>().Any(r => !r.IsErased))
            {
                btr.Erase();
            }
        }
    }

    public static string Write(Transaction tr, Database db, RasterImage raster, RasterSource src, SketchResult result)
    {
        var bt = (BlockTable)tr.GetObject(db.BlockTableId, OpenMode.ForRead);
        string name = UniqueBlockName(bt, src.Name);
        var btr = new BlockTableRecord { Name = name, Origin = Point3d.Origin };
        bt.UpgradeOpen();
        ObjectId btrId = bt.Add(btr);
        tr.AddNewlyCreatedDBObject(btr, true);

        RegisterApp(tr, db);
        var layerTable = (LayerTable)tr.GetObject(db.LayerTableId, OpenMode.ForRead);
        RasterTransform t = src.Transform;
        Point2[]? clip = src.ClipPx;

        foreach (SketchLayer layer in result.Layers)
        {
            if (layer.Polylines.Count == 0)
            {
                continue;
            }

            LayerStyle ls = SketchLayers.For(layer.Id);
            // Есть ширина — толщину даёт геометрия (масштабируется с вставкой), вес линии слоя не нужен
            if (layer.Width.HasValue || layer.Widths != null)
            {
                ls = ls with { LineWeight = 0 };
            }

            EnsureLayer(tr, layerTable, ls);
            double unitsPerPx = Math.Sqrt(t.U.X * t.U.X + t.U.Y * t.U.Y) / t.WidthPx;
            for (int pi = 0; pi < layer.Polylines.Count; pi++)
            {
                IReadOnlyList<Point2> pl = layer.Polylines[pi];
                IReadOnlyList<double>? pw = layer.Widths != null && pi < layer.Widths.Count ? layer.Widths[pi] : null;
                IEnumerable<IReadOnlyList<Point2>> parts = clip == null
                    ? new[] { pl }
                    : PolylineClipper.Clip(pl, clip).Select(p => (IReadOnlyList<Point2>)p);
                foreach (IReadOnlyList<Point2> part in parts)
                {
                    var poly = new Polyline(part.Count) { Layer = ls.Name, ColorIndex = 256 /* ByLayer */ };
                    for (int i = 0; i < part.Count; i++)
                    {
                        Point2 p = t.ToLocalXY(part[i].X, part[i].Y);
                        poly.AddVertexAt(i, new Point2d(p.X, p.Y), 0, 0, 0);
                    }

                    if (layer.Width > 0 && pw == null && unitsPerPx > 0)
                    {
                        poly.ConstantWidth = layer.Width.Value * unitsPerPx;
                    }

                    // Ширины по вершинам: у неподрезанной линии — по вершинам, у подрезанной — средняя
                    if (pw != null && unitsPerPx > 0)
                    {
                        bool whole = ReferenceEquals(part, pl);
                        double mean = 0;
                        if (!whole)
                        {
                            for (int i = 0; i < pw.Count; i++) mean += pw[i];
                            mean /= pw.Count;
                        }

                        for (int i = 0; i < part.Count - 1; i++)
                        {
                            double w0 = whole ? pw[i] : mean, w1 = whole ? pw[i + 1] : mean;
                            poly.SetStartWidthAt(i, w0 * unitsPerPx);
                            poly.SetEndWidthAt(i, w1 * unitsPerPx);
                        }
                    }

                    btr.AppendEntity(poly);
                    tr.AddNewlyCreatedDBObject(poly, true);
                }
            }
        }

        var owner = (BlockTableRecord)tr.GetObject(raster.BlockId, OpenMode.ForWrite);
        var br = new BlockReference(new Point3d(t.Origin.X, t.Origin.Y, t.Origin.Z), btrId);
        owner.AppendEntity(br);
        tr.AddNewlyCreatedDBObject(br, true);
        br.XData = new ResultBuffer(
            new TypedValue((int)DxfCode.ExtendedDataRegAppName, AppName),
            new TypedValue((int)DxfCode.ExtendedDataAsciiString, raster.Handle.ToString()));
        return name;
    }

    private static string? ReadMark(BlockReference br)
    {
        ResultBuffer? xd = br.GetXDataForApplication(AppName);
        if (xd == null)
        {
            return null;
        }

        using (xd)
        {
            TypedValue[] v = xd.AsArray();
            return v.Length > 1 ? v[1].Value as string : null;
        }
    }

    private static void RegisterApp(Transaction tr, Database db)
    {
        var rat = (RegAppTable)tr.GetObject(db.RegAppTableId, OpenMode.ForRead);
        if (!rat.Has(AppName))
        {
            rat.UpgradeOpen();
            var rec = new RegAppTableRecord { Name = AppName };
            rat.Add(rec);
            tr.AddNewlyCreatedDBObject(rec, true);
        }
    }

    private static void EnsureLayer(Transaction tr, LayerTable lt, LayerStyle ls)
    {
        if (lt.Has(ls.Name))
        {
            var existing = (LayerTableRecord)tr.GetObject(lt[ls.Name], OpenMode.ForRead);
            if ((int)existing.LineWeight != ls.LineWeight)
            {
                existing.UpgradeOpen();
                existing.LineWeight = (LineWeight)ls.LineWeight;
            }

            return;
        }

        lt.UpgradeOpen();
        var rec = new LayerTableRecord
        {
            Name = ls.Name,
            Color = Autodesk.AutoCAD.Colors.Color.FromColorIndex(Autodesk.AutoCAD.Colors.ColorMethod.ByAci, ls.Color),
            LineWeight = (LineWeight)ls.LineWeight,
        };
        lt.Add(rec);
        tr.AddNewlyCreatedDBObject(rec, true);
    }

    private static string UniqueBlockName(BlockTable bt, string stem)
    {
        string clean = new string(stem.Select(c => char.IsLetterOrDigit(c) || c == '_' || c == '-' ? c : '_').ToArray());
        for (int n = 1; ; n++)
        {
            string name = $"DWGSKETCH_{clean}_{n}";
            if (!bt.Has(name))
            {
                return name;
            }
        }
    }
}
