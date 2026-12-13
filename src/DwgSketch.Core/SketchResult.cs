using System;
using System.Collections.Generic;
using System.Linq;
using DwgSketch.Core.Json;

namespace DwgSketch.Core;

/// <summary>Слой результата движка: идентификатор, полилинии в пикселях оригинала (начало — левый верхний угол, y вниз)
/// необязательные ширины по вершинам (px оригинала), параллельные Polylines, и постоянную ширину слоя Width (px оригинала;
/// ширина полилинии задаётся долей картинки, чтобы почернение не зависело от размера вставки).</summary>
public sealed record SketchLayer(string Id, IReadOnlyList<IReadOnlyList<Point2>> Polylines,
    IReadOnlyList<IReadOnlyList<double>?>? Widths = null,
    double? Width = null);

/// <summary>Результат движка (result.json, схема v1, SPEC §5).</summary>
public sealed record SketchResult(
    int SchemaVersion,
    string EngineVersion,
    int ImageWidth,
    int ImageHeight,
    string Source,
    string Style,
    IReadOnlyList<SketchLayer> Layers,
    int PolylineCount,
    int VertexCount,
    double Seconds,
    IReadOnlyList<string> Warnings)
{
    public const int SupportedSchemaVersion = 1;

    /// <summary>Разбор и проверка result.json. Неподдерживаемая версия схемы — понятный отказ.</summary>
    public static SketchResult Parse(string json)
    {
        JsonObject root = JsonNode.Parse(json) as JsonObject ?? throw new JsonException("result.json: ожидается объект.");
        int version = (int)root.Number("schemaVersion");
        if (version != SupportedSchemaVersion)
        {
            throw new JsonException(
                $"result.json: версия схемы {version} не поддерживается (нужна {SupportedSchemaVersion}). Обновите плагин или движок.");
        }

        JsonObject image = root.Object("image");
        int width = (int)image.Number("width");
        int height = (int)image.Number("height");
        if (width <= 0 || height <= 0)
        {
            throw new JsonException("result.json: некорректный размер изображения.");
        }

        var layers = new List<SketchLayer>();
        foreach (JsonObject layer in root.Array("layers").Objects)
        {
            var polys = new List<IReadOnlyList<Point2>>();
            var widths = new List<IReadOnlyList<double>?>();
            JsonArray? widthArr = layer.Has("widths") ? layer.Array("widths") : null;
            int polyIndex = -1;
            foreach (JsonNode pn in layer.Array("polylines").Items)
            {
                polyIndex++;
                if (pn is not JsonArray pa)
                {
                    throw new JsonException("result.json: полилиния должна быть массивом точек.");
                }

                var pts = new Point2[pa.Items.Count];
                for (int i = 0; i < pts.Length; i++)
                {
                    if (pa.Items[i] is not JsonArray pt || pt.Items.Count < 2 || pt.Items[0] is not JsonNumber x || pt.Items[1] is not JsonNumber y)
                    {
                        throw new JsonException("result.json: точка должна быть [x, y].");
                    }

                    pts[i] = new Point2(x.Value, y.Value);
                }

                if (pts.Length >= 2)
                {
                    polys.Add(pts);
                    IReadOnlyList<double>? w = null;
                    if (widthArr != null && polyIndex < widthArr.Items.Count && widthArr.Items[polyIndex] is JsonArray wa && wa.Items.Count == pts.Length)
                    {
                        w = wa.Items.Select(n => n is JsonNumber jn ? jn.Value : 0.0).ToArray();
                    }

                    widths.Add(w);
                }
            }

            layers.Add(new SketchLayer(layer.String("id"), polys, widthArr != null ? widths : null, layer.Has("width") ? layer.Number("width") : null));
        }

        JsonObject stats = root.OptObject("stats");
        var warnings = root.OptArray("warnings").Items.OfType<JsonString>().Select(s => s.Value).ToList();
        return new SketchResult(
            version,
            root.OptString("engineVersion") ?? string.Empty,
            width,
            height,
            image.OptString("source") ?? string.Empty,
            root.OptString("style") ?? string.Empty,
            layers,
            layers.Sum(l => l.Polylines.Count),
            layers.Sum(l => l.Polylines.Sum(p => p.Count)),
            stats.OptNumber("seconds", 0),
            warnings);
    }
}
