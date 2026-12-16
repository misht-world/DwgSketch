using System;
using System.IO;
using System.Text;
using DwgSketch.Core.Json;

namespace DwgSketch.Acad;

/// <summary>Настройки в %APPDATA%\DwgSketch\settings.json (SPEC §3.3).</summary>
public sealed class Settings
{
    public string PythonPath { get; set; } = "python";
    /// <summary>Папка, где лежит пакет dwgsketch_engine (обычно «engine» репозитория).</summary>
    public string EnginePath { get; set; } = string.Empty;
    public string Style { get; set; } = "engrave";
    /// <summary>Плотность штриховки: light / normal / dense.</summary>
    public string Density { get; set; } = "normal";
    /// <summary>Детализация 1 (минимум) … 7 (максимум).</summary>
    public int Detail { get; set; } = 3;
    /// <summary>Множитель толщины линий (1 — по умолчанию; 0,7 тоньше, 1,5 толще).</summary>
    public double LineScale { get; set; } = 1.0;
    /// <summary>Глубина неровной обрезки краёв рисунка, доля длинной стороны (0 — выключено, по умолчанию 0,10).</summary>
    public double Edge { get; set; } = 0.10;
    /// <summary>Спрашивать подтверждение, когда для растра уже есть рисунок (по умолчанию нет: старый рисунок заменяется).</summary>
    public bool ConfirmReplace { get; set; }
    /// <summary>Скрывать исходный растр после обработки: yes — скрывать без вопроса (по умолчанию), ask — спросить, no — не трогать.</summary>
    public string HideSource { get; set; } = "yes";
    /// <summary>Нарезка SAM, стекло и тени (false — классический режим без них).</summary>
    public bool Regions { get; set; } = true;

    public static string Dir => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "DwgSketch");
    public static string FilePath => Path.Combine(Dir, "settings.json");

    public static Settings Load()
    {
        var s = new Settings();
        if (!File.Exists(FilePath))
        {
            return s;
        }

        var o = (JsonObject)JsonNode.Parse(File.ReadAllText(FilePath, Encoding.UTF8));
        s.PythonPath = o.OptString("pythonPath") ?? s.PythonPath;
        s.EnginePath = o.OptString("enginePath") ?? s.EnginePath;
        s.Style = o.OptString("style") ?? s.Style;
        s.Density = o.OptString("density") ?? s.Density;
        s.LineScale = Math.Max(0.2, Math.Min(5.0, o.OptNumber("lineScale", s.LineScale)));
        s.Edge = Math.Max(0.0, Math.Min(0.3, o.OptNumber("edge", s.Edge)));
        s.ConfirmReplace = o.OptBool("confirmReplace", s.ConfirmReplace);
        s.HideSource = o.OptString("hideSource") ?? s.HideSource;
        s.Regions = o.OptBool("regions", s.Regions);
        s.Detail = Math.Max(1, Math.Min(7, (int)o.OptNumber("detail", s.Detail)));
        return s;
    }

    public void Save()
    {
        Directory.CreateDirectory(Dir);
        var o = new JsonObject
        {
            ["pythonPath"] = new JsonString(PythonPath),
            ["enginePath"] = new JsonString(EnginePath),
            ["style"] = new JsonString(Style),
            ["density"] = new JsonString(Density),
            ["detail"] = new JsonNumber(Detail),
            ["lineScale"] = new JsonNumber(LineScale),
            ["edge"] = new JsonNumber(Edge),
            ["confirmReplace"] = new JsonBool(ConfirmReplace),
            ["hideSource"] = new JsonString(HideSource),
            ["regions"] = new JsonBool(Regions),
        };
        File.WriteAllText(FilePath, o.ToJson(), new UTF8Encoding(false));
    }
}
