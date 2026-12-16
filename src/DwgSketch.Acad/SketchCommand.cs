using System;
using System.IO;
using System.Text;
using Autodesk.AutoCAD.ApplicationServices;
using Autodesk.AutoCAD.DatabaseServices;
using Autodesk.AutoCAD.EditorInput;
using Autodesk.AutoCAD.Runtime;
using DwgSketch.Core;

namespace DwgSketch.Acad;

/// <summary>Команда DWGSKETCH (SPEC §11).</summary>
public sealed class SketchCommand
{
    [CommandMethod("DWGSKETCH")]
    public void Run()
    {
        Document doc = Application.DocumentManager.MdiActiveDocument;
        Editor ed = doc.Editor;
        Database db = doc.Database;
        try
        {
            RunCore(doc, ed, db);
        }
        catch (System.Exception ex) when (ex is not Autodesk.AutoCAD.Runtime.Exception)
        {
            ed.WriteMessage($"\nDWGSKETCH: {ex.Message}\n");
        }
    }

    private static void RunCore(Document doc, Editor ed, Database db)
    {
        Settings settings = Settings.Load();

        var peo = new PromptEntityOptions("\nВыберите растровое изображение: ");
        peo.SetRejectMessage("\nНужен растр (RasterImage), вставленный через IMAGEATTACH.");
        peo.AddAllowedClass(typeof(RasterImage), true);
        PromptEntityResult per = ed.GetEntity(peo);
        if (per.Status != PromptStatus.OK)
        {
            return;
        }

        string style = AskStyle(ed, settings);
        if (style.Length == 0)
        {
            return;
        }

        string json = Path.Combine(Path.GetTempPath(), "dwgsketch_" + Guid.NewGuid().ToString("N") + ".json");
        RasterSource src;
        ObjectId rasterId = per.ObjectId;
        using (Transaction tr = db.TransactionManager.StartTransaction())
        {
            src = RasterSource.Read(tr, (RasterImage)tr.GetObject(rasterId, OpenMode.ForRead), db);
            tr.Commit();
        }

        if (!src.Transform.IsPlanarXY)
        {
            ed.WriteMessage("\nРастр не параллелен плоскости XY — пока не поддерживается.\n");
            return;
        }

        var sw = System.Diagnostics.Stopwatch.StartNew();
        int lastStage = -1;
        string stage = string.Empty;
        using var meter = new ProgressMeter();
        meter.Start("DwgSketch");
        meter.SetLimit(100);
        int last = 0;
        EngineRunner.Outcome outcome = EngineRunner.Run(settings, src.FilePath, json, style, settings.Density, settings.Detail, settings.LineScale, settings.Edge, src.ClipPx, (v, st) =>
        {
            for (; last < v; last++) meter.MeterProgress();
            if (st != stage) { stage = st; ed.WriteMessage($"\nОбработка… {v}% ({st})"); }
            lastStage = v;
        });
        meter.Stop();
        _ = lastStage;

        if (outcome.Cancelled) { ed.WriteMessage("\nОтменено.\n"); TryDelete(json); return; }
        if (!outcome.Ok) { ed.WriteMessage($"\nОшибка движка: {outcome.Error}\n"); TryDelete(json); return; }

        SketchResult result;
        try { result = SketchResult.Parse(File.ReadAllText(json, Encoding.UTF8)); }
        catch (Core.Json.JsonException ex) { ed.WriteMessage($"\n{ex.Message}\n"); return; }
        finally { TryDelete(json); }

        string? limit = SketchLimits.Check(result);
        if (limit != null) ed.WriteMessage($"\n{limit}");
        if (result.VertexCount > SketchLimits.MaxVertices) return;
        foreach (string w in result.Warnings) ed.WriteMessage($"\nПредупреждение: {w}");

        using (doc.LockDocument())
        using (Transaction tr = db.TransactionManager.StartTransaction())
        {
            var raster = (RasterImage)tr.GetObject(rasterId, OpenMode.ForRead);
            var previous = DrawingWriter.FindPrevious(tr, raster);
            bool replace = false;
            if (previous.Count > 0)
            {
                replace = !settings.ConfirmReplace || AskYesNo(ed, "\nДля этого растра уже есть рисунок. Заменить?", true);
            }

            if (replace) DrawingWriter.RemovePrevious(tr, previous);
            DrawingWriter.Write(tr, db, raster, src, result);
            tr.Commit();
        }

        ed.WriteMessage($"\nГотово: {result.PolylineCount:N0} полилиний, {sw.Elapsed.TotalSeconds:0} с.");
        bool hide = settings.HideSource switch
        {
            "yes" => true,
            "no" => false,
            _ => AskYesNo(ed, "\nСкрыть исходное изображение?", true),
        };
        if (hide)
        {
            using (doc.LockDocument())
            using (Transaction tr = db.TransactionManager.StartTransaction())
            {
                var raster = (RasterImage)tr.GetObject(rasterId, OpenMode.ForWrite);
                raster.Visible = false;
                tr.Commit();
            }
        }

        ed.Regen();
        ed.WriteMessage("\n");
    }

    private static string AskStyle(Editor ed, Settings s)
    {
        while (true)
        {
            var o = new PromptKeywordOptions($"\nСтиль [Гравюра/Скетч/Контур/Настройки] (детализация {s.Detail}, плотность {DensityRu(s.Density)})")
            {
                AllowNone = true,
            };
            o.Keywords.Add("engrave", "Гравюра", "Гравюра");
            o.Keywords.Add("sketch", "Скетч", "Скетч");
            o.Keywords.Add("outline", "Контур", "Контур");
            o.Keywords.Add("settings", "Настройки", "Настройки");
            o.Keywords.Default = s.Style is "sketch" or "outline" ? s.Style : "engrave";
            PromptResult r = ed.GetKeywords(o);
            if (r.Status == PromptStatus.None)
            {
                return o.Keywords.Default;
            }

            if (r.Status != PromptStatus.OK)
            {
                return string.Empty;
            }

            if (r.StringResult != "settings")
            {
                return r.StringResult;
            }

            AskSettings(ed, s);
        }
    }

    /// <summary>Детализация 1–7, плотность и обрезка краёв прямо в команде; последний выбор сохраняется в settings.json.</summary>
    private static void AskSettings(Editor ed, Settings s)
    {
        var d = new PromptIntegerOptions("\nДетализация 1 (минимум) … 7 (максимум; 5 — очень детально)")
        {
            LowerLimit = 1,
            UpperLimit = 7,
            DefaultValue = s.Detail,
            UseDefaultValue = true,
        };
        PromptIntegerResult dr = ed.GetInteger(d);
        if (dr.Status == PromptStatus.OK)
        {
            s.Detail = dr.Value;
        }

        var p = new PromptKeywordOptions("\nПлотность штриховки [Редко/Обычно/Густо]") { AllowNone = true };
        p.Keywords.Add("light", "Редко", "Редко");
        p.Keywords.Add("normal", "Обычно", "Обычно");
        p.Keywords.Add("dense", "Густо", "Густо");
        p.Keywords.Default = s.Density is "light" or "dense" ? s.Density : "normal";
        PromptResult pr = ed.GetKeywords(p);
        s.Density = pr.Status == PromptStatus.None ? p.Keywords.Default : pr.Status == PromptStatus.OK ? pr.StringResult : s.Density;

        var e = new PromptDoubleOptions("\nНеровная обрезка краёв, % от размера рисунка (0 — выключена, до 30)")
        {
            AllowNegative = false,
            DefaultValue = Math.Round(s.Edge * 100.0, 1),
            UseDefaultValue = true,
        };
        PromptDoubleResult er = ed.GetDouble(e);
        if (er.Status == PromptStatus.OK)
        {
            s.Edge = Math.Max(0.0, Math.Min(30.0, er.Value)) / 100.0;
        }

        s.Save();
    }

    private static string DensityRu(string d) => d switch { "light" => "редко", "dense" => "густо", _ => "обычно" };

    private static bool AskYesNo(Editor ed, string message, bool defaultYes)
    {
        var o = new PromptKeywordOptions(message + " [Да/Нет]") { AllowNone = true };
        o.Keywords.Add("Yes", "Да", "Да");
        o.Keywords.Add("No", "Нет", "Нет");
        o.Keywords.Default = defaultYes ? "Yes" : "No";
        PromptResult r = ed.GetKeywords(o);
        return r.Status == PromptStatus.None ? defaultYes : r.Status == PromptStatus.OK && r.StringResult == "Yes";
    }

    private static void TryDelete(string path)
    {
        try { File.Delete(path); } catch (IOException) { }
    }
}
